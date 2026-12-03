"""Quantify sampler/trainer mismatch and sequence-level effective sample size."""
import argparse
import csv
import json
import math
from pathlib import Path

from training.data import load_groups
from training.scores import key


def summarize(groups, scores, cap, csv_path=None):
    sequence_weights = []
    count = clipped = 0
    log_ratios = []
    for row in groups:
        for ids, behavior in zip(row["token_ids"], row["behavior_logprobs"], strict=True):
            old, _ = scores[key(row["prompt_ids"], ids)]
            diffs = [a - b for a, b in zip(old, behavior, strict=True)]
            sequence_weights.append(sum(diffs))
            count += len(diffs)
            clipped += sum(x > math.log(cap) for x in diffs)
            if csv_path:
                log_ratios.extend(diffs)
    # Divide the weights by their maximum before exponentiating to avoid overflow.
    maximum = max(sequence_weights)
    weights = [math.exp(w - maximum) for w in sequence_weights]
    ess = sum(weights) ** 2 / sum(w * w for w in weights)
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["log_old_over_behavior"])
            writer.writerows((x,) for x in log_ratios)
    return dict(tokens=count, cap=cap, truncated_fraction=clipped / count,
                completions=len(weights), sequence_ess=ess, ess_fraction=ess / len(weights))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts", required=True)
    p.add_argument("--score-cache", required=True)
    p.add_argument("--cap", type=float, default=2)
    p.add_argument("--token-csv")
    args = p.parse_args()
    if args.cap <= 0:
        p.error("cap must be positive")
    scores = json.loads(Path(args.score_cache).read_text(encoding="utf-8"))["scores"]
    print(json.dumps(summarize(load_groups(args.rollouts), scores, args.cap, args.token_csv), indent=2))


if __name__ == "__main__":
    main()
