"""Run a two-batch CPU smoke test or train with Bhaskera's model builder."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from training.data import dpo_batches, filter_policy_groups, load_groups
from training.engine import train
from training.scores import load_cache, score_identity, write_cache


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 16)
        self.recurrence = nn.GRU(16, 16, batch_first=True)
        self.head = nn.Linear(16, 16)

    def forward(self, input_ids, attention_mask, use_cache):
        hidden, _ = self.recurrence(self.embedding(input_ids))
        return SimpleNamespace(logits=self.head(hidden))


def smoke_rows(objective):
    n = 2 if objective == "dpo" else 8
    return [dict(prompt_ids=[1, 2, prompt], token_ids=[[i + 4, 3] for i in range(n)],
                 behavior_logprobs=[[-2.8, -2.8]] * n, rewards=[1.] + [0.] * (n - 1))
            for prompt in (4, 5)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objective", choices=("dpo", "corrected", "naive"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--rollouts", nargs="+")
    parser.add_argument("--pairs")
    parser.add_argument("--output")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, help="stop after this many optimizer updates")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--cap", type=float, default=2)
    parser.add_argument("--prepass-output")
    parser.add_argument("--score-cache")
    parser.add_argument("--initial-adapter")
    parser.add_argument("--reference", choices=("base", "initial"), default="base")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if not args.prepass_output and not args.objective:
        parser.error("training requires --objective")
    if args.prepass_output and (args.smoke or args.score_cache or args.objective not in (None, "dpo")):
        parser.error("prepass scores full groups or DPO pairs")
    scores = None
    same_reference = args.reference == "initial" or not args.initial_adapter
    torch.manual_seed(42)
    if args.smoke:
        rows = smoke_rows(args.objective)
        model = TinyPolicy()
        reference_context = nullcontext
        device = torch.device("cpu")
    else:
        from bhaskera.config import load_config
        from bhaskera.models import build_model

        if not all((args.config, args.rollouts, args.output or args.prepass_output)) or (args.objective == "dpo" and not args.pairs):
            parser.error("training requires --config, --rollouts, --output and --pairs for DPO")
        rows = [row for path in args.rollouts for row in load_groups(path)]
        if args.objective == "dpo":
            rows = list(dpo_batches(rows, args.pairs))
        elif args.objective in ("corrected", "naive"):
            rows = filter_policy_groups(rows)
            if not rows:
                parser.error("policy-gradient training requires groups with mixed rewards")
        device = torch.device("cuda")
        config = load_config(args.config)
        if args.prepass_output:
            config.model.dtype = "bfloat16"
            config.model.quantization = "none"
        model, _ = build_model(config, device)
        if args.prepass_output and (getattr(model, "is_loaded_in_4bit", False)
                                   or getattr(model, "is_loaded_in_8bit", False)
                                   or model.get_input_embeddings().weight.dtype != torch.bfloat16):
            raise ValueError("the scoring prepass requires unquantized BF16 base weights")
        if args.initial_adapter:
            from peft import set_peft_model_state_dict
            from peft.utils.save_and_load import load_peft_weights

            weights = load_peft_weights(args.initial_adapter, device=str(device))
            loaded = set_peft_model_state_dict(model, weights)
            if loaded.unexpected_keys or any("lora_" in name for name in loaded.missing_keys):
                raise ValueError("initial adapter does not match configured LoRA modules")
        reference_context = model.disable_adapter
        if args.prepass_output:
            identity = score_identity(args.config, args.initial_adapter, args.reference,
                                      base_model=config.model.name)
            if args.initial_adapter:
                write_cache(model, rows, device, reference_context, same_reference, identity, args.prepass_output)
            else:
                with reference_context():
                    write_cache(model, rows, device, reference_context, True, identity, args.prepass_output)
            return
        if args.score_cache:
            identity = score_identity(args.config, args.initial_adapter, args.reference,
                                      base_model=config.model.name)
            legacy = None
            if not args.initial_adapter:
                legacy = score_identity(args.config, None, args.reference)
            scores = load_cache(args.score_cache, rows, device, identity, legacy_identity=legacy)
        elif args.initial_adapter:
            raise ValueError("warm-start training requires a BF16 prepass cache")
    for metrics in train(model, rows, args.objective, device, reference_context,
                         epochs=1 if args.smoke else args.epochs, lr=args.lr, cap=args.cap, scores=scores,
                         same_reference=same_reference, check_initial_policy=True, max_steps=args.max_steps):
        print(json.dumps(metrics), flush=True)
    if not args.smoke:
        model.save_pretrained(Path(args.output))


if __name__ == "__main__":
    main()
