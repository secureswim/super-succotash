"""Standalone KTO training and CPU smoke test for verified Round-0 rollouts."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch import nn

from training.data import load_groups


class KTOBatch(NamedTuple):
    prompts: tuple[list[int], ...]
    completions: tuple[list[int], ...]
    labels: tuple[bool, ...]
    shifted_completions: tuple[list[int], ...]


def kto_batches(groups, batch_size, seed=42):
    """Build unpaired examples directly from the saved IDs and verifier rewards."""
    if batch_size < 2:
        raise ValueError("KTO batch size must be at least two")
    examples = []
    for row in groups:
        for ids, reward in zip(row["token_ids"], row["rewards"], strict=True):
            if reward not in (0, 1):
                raise ValueError("KTO requires binary verifier rewards")
            examples.append((row["prompt_ids"], ids, bool(reward)))
    if {label for _, _, label in examples} != {False, True}:
        raise ValueError("KTO requires both verifier labels")

    random.Random(seed).shuffle(examples)
    first_prompt, first_completion, _ = examples[0]
    other_completion = next((ids for prompt, ids, _ in examples if prompt != first_prompt), None)
    if other_completion is None:
        raise ValueError("KTO needs distinct prompts for the shifted KL examples")
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        prompts, completions, labels = zip(*batch)
        shifted = []
        for prompt, (donor_prompt, donor_ids, _) in zip(prompts, batch[1:] + batch[:1], strict=True):
            if prompt == donor_prompt:
                # The cut-off batch or adjacent examples can share a prompt.
                donor_ids = other_completion if prompt == first_prompt else first_completion
            shifted.append(donor_ids)
        yield KTOBatch(prompts, completions, labels, tuple(shifted))


def kto(current, reference, shifted_current, shifted_reference, desirable, *,
        beta=0.1, desirable_weight=1.0, undesirable_weight=1.0):
    """KTO over sequence log-probability sums, with a detached shifted KL estimate."""
    log_ratio = current - reference.detach()
    kl = (shifted_current.detach() - shifted_reference.detach()).mean().clamp_min(0)
    margin = log_ratio - kl
    signed_margin = torch.where(desirable, margin, -margin)
    weight = torch.where(desirable, desirable_weight, undesirable_weight)
    loss = (weight * torch.sigmoid(-beta * signed_margin)).mean()
    return loss, {"kl": kl.item(), "mean_log_ratio": log_ratio.detach().mean().item(),
                  "desirable": desirable.sum().item(), "undesirable": (~desirable).sum().item()}


def batch_completion_logprobs(model, prompts, answers, device):
    width = max(len(prompt) + len(answer) for prompt, answer in zip(prompts, answers, strict=True))
    tokens = torch.zeros((len(answers), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for index, (prompt, answer) in enumerate(zip(prompts, answers, strict=True)):
        ids = prompt + answer
        tokens[index, :len(ids)] = torch.tensor(ids, device=device)
        mask[index, :len(ids)] = 1
    logits = model(input_ids=tokens, attention_mask=mask, use_cache=False).logits
    begin = min(map(len, prompts)) - 1
    shifted = logits[:, begin:-1].float()
    selected = shifted.gather(-1, tokens[:, begin + 1:].unsqueeze(-1)).squeeze(-1)
    logprobs = selected - shifted.logsumexp(-1)
    offsets = [len(prompt) - 1 - begin for prompt in prompts]
    return [logprobs[i, offset:offset + len(answer)]
            for i, (offset, answer) in enumerate(zip(offsets, answers, strict=True))]


def completion_sums(model, prompts, answers, device):
    return torch.stack([scores.sum() for scores in batch_completion_logprobs(model, prompts, answers, device)])


@torch.no_grad()
def kto_reference_scores(model, batches, device):
    model.eval()
    return [(completion_sums(model, batch.prompts, batch.completions, device).cpu(),
             completion_sums(model, batch.prompts, batch.shifted_completions, device).cpu())
            for batch in batches]


def train_kto(model, batches, reference_scores, device, *, epochs, lr, beta, desirable_weight,
              undesirable_weight, check_gradients=False):
    model.eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    for epoch in range(epochs):
        for step, (batch, (reference, shifted_reference)) in enumerate(zip(batches, reference_scores, strict=True)):
            with torch.no_grad():
                shifted_current = completion_sums(model, batch.prompts, batch.shifted_completions, device)
            current = completion_sums(model, batch.prompts, batch.completions, device)
            labels = torch.tensor(batch.labels, device=device)
            loss, metrics = kto(current, reference.to(device), shifted_current, shifted_reference.to(device), labels,
                                beta=beta, desirable_weight=desirable_weight, undesirable_weight=undesirable_weight)
            optimizer.zero_grad()
            if check_gradients and not torch.isfinite(loss):
                raise ValueError("KTO smoke test produced a non-finite loss")
            loss.backward()
            if check_gradients:
                norm = torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
                if norm == 0:
                    raise ValueError("KTO smoke test produced zero gradients")
                metrics["gradient_norm"] = norm.item()
            optimizer.step()
            yield dict(epoch=epoch, step=step, loss=loss.item(), **metrics)


class TinyPolicy(nn.Module):
    def __init__(self, vocab_size=16):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 16)
        self.recurrence = nn.GRU(16, 16, batch_first=True)
        self.head = nn.Linear(16, vocab_size)

    def forward(self, input_ids, attention_mask, use_cache):
        hidden, _ = self.recurrence(self.embedding(input_ids))
        return SimpleNamespace(logits=self.head(hidden))


def kto_smoke_model(batches):
    first = batches[0]
    second = next((batch for batch in batches[1:] if len(set(first.labels + batch.labels)) == 2), None)
    if second is None:
        raise ValueError("KTO smoke test needs two batches covering both labels")
    selected = [first, second]
    # Compact vocabulary for a tiny CPU policy while preserving token identity and positions.
    tokens = sorted({token for batch in selected
                     for ids in (*batch.prompts, *batch.completions, *batch.shifted_completions)
                     for token in ids})
    vocab = {token: index + 1 for index, token in enumerate(tokens)}

    def encode(sequences):
        return tuple([vocab[token] for token in ids] for ids in sequences)

    batches = [KTOBatch(encode(batch.prompts), encode(batch.completions), batch.labels,
                        encode(batch.shifted_completions)) for batch in selected]
    return TinyPolicy(len(vocab) + 1), batches


def require_bf16(model):
    if (getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False)
            or model.get_input_embeddings().weight.dtype != torch.bfloat16):
        raise ValueError("the scoring prepass requires unquantized BF16 base weights")


def run_kto(args):
    if args.rollouts:
        groups = [row for path in args.rollouts for row in load_groups(path)]
    else:
        groups = [dict(prompt_ids=[1, 2, prompt], token_ids=[[i + 4, 3] for i in range(8)],
                       rewards=[1] + [0] * 7) for prompt in (4, 5)]
    batches = list(kto_batches(groups, args.batch_size))
    if args.smoke:
        device = torch.device("cpu")
        model, batches = kto_smoke_model(batches)
        scores = kto_reference_scores(deepcopy(model), batches, device)
    else:
        from bhaskera.config import load_config
        from bhaskera.models import build_model

        device = torch.device("cuda")
        reference_config = load_config(args.config)
        reference_config.model.dtype = "bfloat16"
        reference_config.model.quantization = "none"
        reference_config.lora.enabled = False
        reference_model, _ = build_model(reference_config, device)
        require_bf16(reference_model)
        scores = kto_reference_scores(reference_model, batches, device)
        del reference_model
        model, _ = build_model(load_config(args.config), device)

    for metrics in train_kto(model, batches, scores, device, epochs=1 if args.smoke else args.epochs,
                             lr=args.lr, beta=args.beta, desirable_weight=args.desirable_weight,
                             undesirable_weight=args.undesirable_weight, check_gradients=args.smoke):
        print(json.dumps(metrics), flush=True)
    if not args.smoke:
        output = Path(args.output)
        model.save_pretrained(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run two optimizer steps on CPU with a tiny model")
    parser.add_argument("--config", help="Bhaskera configuration for the NF4 QLoRA run")
    parser.add_argument("--rollouts", nargs="+", help="Original rollout JSONL with saved token IDs and verifier rewards")
    parser.add_argument("--output", help="Directory for the trained PEFT adapter")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--desirable-weight", type=float, default=1.0)
    parser.add_argument("--undesirable-weight", type=float, default=1.0)
    args = parser.parse_args()
    if not args.smoke and not all((args.config, args.rollouts, args.output)):
        parser.error("KTO training requires --config, --rollouts, and --output")
    if args.batch_size < 2:
        parser.error("KTO batch size must be at least two")
    if args.epochs < 1 or any(not math.isfinite(value) or value <= 0 for value in (
            args.lr, args.beta, args.desirable_weight, args.undesirable_weight)):
        parser.error("KTO requires positive epochs, learning rate, beta, and class weights")
    torch.manual_seed(42)
    run_kto(args)


if __name__ == "__main__":
    main()
