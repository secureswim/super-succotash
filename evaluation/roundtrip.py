"""C5 comparison of a merged HF policy and its GGUF adapter on the same prompts.

Omit --peft and --adapter to run the base-only control: the HF base against the
same GGUF base with no adapter. That control measures the quantization gap alone.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch
from transformers import StoppingCriteria

from environment.campus import CHAT_TEMPLATE_DATE, load_lab
from sampler.rollouts import checksum, worker
from training.engine import completion_logprobs


class StopOnGreedyMismatch(StoppingCriteria):
    """End generation once the two token sequences cannot match exactly."""

    def __init__(self, prompt_length, expected):
        self.prompt_length = prompt_length
        self.expected = expected

    def __call__(self, input_ids, scores, **kwargs):
        index = input_ids.shape[1] - self.prompt_length - 1
        if index >= len(self.expected):
            return torch.ones(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        return input_ids[:, -1] != self.expected[index]


def first_divergence(a, b):
    """Index of the first differing token, or None when the sequences are equal."""
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def hf_logprobs_at(model, ids):
    """Next-token log-probabilities after the given token IDs."""
    logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].float()
    return logits.log_softmax(-1)


def compare(model, tokenizer, request, sqlkit, tasks, limit):
    matches = 0
    hf_nll, gguf_nll, count = 0.0, 0.0, 0
    details = []
    for task in tasks:
        messages = sqlkit.render_prompt(task)
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               date_string=CHAT_TEMPLATE_DATE)
        result = request(dict(prompt_ids=prompt, mode="naive", seed=0, max_tokens=limit,
                              count=1, greedy=True))
        gguf_ids = result["answers"][0]["ids"]
        tokens = torch.tensor([prompt])
        hf_ids = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                do_sample=False, max_new_tokens=limit,
                                stopping_criteria=[StopOnGreedyMismatch(len(prompt), gguf_ids)],
                                pad_token_id=tokenizer.eos_token_id)[0, len(prompt):].tolist()
        matches += hf_ids == gguf_ids

        # Where the two greedy paths split, how close was the choice in each engine?
        # A small gap means a near-tie that any small numeric change can flip.
        split = first_divergence(hf_ids, gguf_ids)
        detail = dict(task_id=task["task_id"], gguf_tokens=len(gguf_ids), first_divergence=split,
                      matched_prefix_fraction=1.0 if split is None else split / max(len(gguf_ids), 1))
        if split is not None and split < len(hf_ids) and split < len(gguf_ids):
            hf_token, gguf_token = hf_ids[split], gguf_ids[split]
            shared = gguf_ids[:split]
            hf_lp = hf_logprobs_at(model, prompt + shared)
            gguf_lp_hf = request(dict(prompt_ids=prompt, ids=shared + [hf_token]))["logprobs"][-1]
            gguf_lp_gguf = request(dict(prompt_ids=prompt, ids=shared + [gguf_token]))["logprobs"][-1]
            detail.update(
                hf_token=tokenizer.decode([hf_token]), gguf_token=tokenizer.decode([gguf_token]),
                hf_gap=(hf_lp[hf_token] - hf_lp[gguf_token]).item(),
                gguf_gap=gguf_lp_gguf - gguf_lp_hf,
            )
        details.append(detail)

        # Both score the exact same fixed, verifier-backed SQL continuation.
        completion = tokenizer.encode(f"```sql\n{task['gold_sql']}\n```", add_special_tokens=False)
        row = dict(prompt_ids=prompt, token_ids=[completion])
        hf_nll -= completion_logprobs(model, row, "cpu")[0].sum().item()
        gguf_nll -= sum(request(dict(prompt_ids=prompt, ids=completion))["logprobs"])
        count += len(completion)
    gaps = [d["hf_gap"] for d in details if "hf_gap" in d]
    return dict(prompts=len(tasks), greedy_exact_matches=matches, agreement=matches / len(tasks),
                mean_matched_prefix_fraction=sum(d["matched_prefix_fraction"] for d in details) / len(details),
                median_hf_gap_at_divergence=median(gaps) if gaps else None,
                divergences_with_hf_gap_below_0_5=sum(g < 0.5 for g in gaps),
                fixed_target_tokens=count, hf_perplexity=math.exp(hf_nll / count),
                gguf_perplexity=math.exp(gguf_nll / count), per_prompt=details)


def main():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("hf", "sampler", "model"):
        p.add_argument(f"--{arg}", required=True)
    p.add_argument("--peft", help="PEFT adapter directory; omit with --adapter for the base-only control")
    p.add_argument("--adapter", help="the same adapter converted to GGUF")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--lab", default="lab")
    p.add_argument("--hf-offload", type=Path,
                   help="offload HF weights to this directory when CPU memory is limited")
    p.add_argument("--hf-merged", type=Path,
                   help="load a pre-merged FP32 HF snapshot for the supplied PEFT adapter")
    args = p.parse_args()
    if bool(args.peft) != bool(args.adapter):
        p.error("pass both --peft and --adapter, or neither for the base-only control")
    if args.hf_merged and not args.peft:
        p.error("--hf-merged requires --peft and --adapter")
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.hf, local_files_only=True)
    storage = {}
    adapter_storage = {}
    if args.hf_offload:
        storage = dict(device_map="auto", max_memory={"cpu": "2GiB"},
                       offload_folder=str(args.hf_offload))
        adapter_storage = dict(offload_dir=str(args.hf_offload))
    base = AutoModelForCausalLM.from_pretrained(
        args.hf_merged or args.hf, torch_dtype=torch.float32, local_files_only=True, **storage)
    model = (PeftModel.from_pretrained(base, args.peft, **adapter_storage).merge_and_unload()
             if args.peft and not args.hf_merged else base).eval()
    sqlkit, _ = load_lab(args.lab)
    tasks = sqlkit.load_tasks("train")[:20]
    with torch.inference_mode(), worker(args) as request:
        result = compare(model, tokenizer, request, sqlkit, tasks, args.max_tokens)
    result.update(gguf_model_sha256=checksum(args.model), gguf_adapter_sha256=checksum(args.adapter),
                  peft=args.peft, control="base-only" if not args.peft else "adapter")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
