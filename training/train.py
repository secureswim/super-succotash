"""Run a two-batch CPU smoke test or train with Bhaskera's model builder."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from training.data import dpo_batches, load_groups
from training.engine import train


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
    parser.add_argument("--objective", choices=("dpo", "corrected", "naive"), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--rollouts")
    parser.add_argument("--pairs")
    parser.add_argument("--output")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--cap", type=float, default=2)
    args = parser.parse_args()
    torch.manual_seed(42)
    if args.smoke:
        rows = smoke_rows(args.objective)
        model = TinyPolicy()
        reference_context = nullcontext
        device = torch.device("cpu")
    else:
        from bhaskera.config import load_config
        from bhaskera.models import build_model

        if not all((args.config, args.rollouts, args.output)) or (args.objective == "dpo" and not args.pairs):
            parser.error("training requires --config, --rollouts, --output and --pairs for DPO")
        rows = load_groups(args.rollouts)
        if args.objective == "dpo":
            rows = list(dpo_batches(rows, args.pairs))
        device = torch.device("cuda")
        model, _ = build_model(load_config(args.config), device)
        reference_context = model.disable_adapter
    for metrics in train(model, rows, args.objective, device, reference_context,
                         epochs=1 if args.smoke else args.epochs, lr=args.lr, cap=args.cap):
        print(json.dumps(metrics), flush=True)
    if not args.smoke:
        model.save_pretrained(Path(args.output))


if __name__ == "__main__":
    main()
