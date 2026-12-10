"""Summarize saved R2 teacher-forced scores without loading a model."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from training.data import dpo_batches, load_groups


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def batch_key(row):
    encoded = json.dumps([row["prompt_ids"], row["token_ids"]], separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def summarize(rollouts, pairs, cache_path, scored_pairs, scored_gold):
    rows = list(dpo_batches(load_groups(rollouts), pairs))
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))["batches"]
    r2 = sorted(read_jsonl(scored_pairs), key=lambda row: row["i"])
    chosen, rejected, shared = [], [], []
    for index, (row, scores) in enumerate(zip(rows, r2, strict=True)):
        if scores["i"] != index or scores["arm"] != "r2" or scores["task_id"] != row["task_id"]:
            raise ValueError(f"Unexpected saved score record at pair {index}")
        old = cache[batch_key(row)]
        changes = []
        for side, token_ids, (before, _) in zip(
                ("chosen", "rejected"), row["token_ids"], old, strict=True):
            delta = [a - b for a, b, _ in zip(scores[side], before, token_ids, strict=True)]
            changes.append(delta)
        chosen.append(sum(changes[0]))
        rejected.append(sum(changes[1]))
        for index, (a, b) in enumerate(zip(*row["token_ids"])):
            if a != b:
                break
            shared.append(changes[0][index])
    gold = read_jsonl(scored_gold)
    if len({row["task_id"] for row in gold}) != len(gold):
        raise ValueError("Duplicate gold task")
    gold_tokens = sum(row["n"] for row in gold)
    return {
        "pairs": len(rows),
        "chosen_declined": sum(value < 0 for value in chosen),
        "rejected_declined": sum(value < 0 for value in rejected),
        "chosen_median_change_nats": statistics.median(chosen),
        "rejected_median_change_nats": statistics.median(rejected),
        "shared_prefix_tokens": len(shared),
        "shared_prefix_mean_change_nats": statistics.mean(shared),
        "gold_tasks": len(gold),
        "gold_tasks_declined": sum(sum(row["r2"]) < sum(row["r1"]) for row in gold),
        "gold_nll_per_token": {
            arm: -sum(sum(row[arm]) for row in gold) / gold_tokens for arm in ("base", "r1", "r2")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", default="results/round1.jsonl")
    parser.add_argument("--pairs", default="results/pairs1.jsonl")
    parser.add_argument("--cache", default="build/round2-results/results/round2-pair-scores.json")
    parser.add_argument("--evidence", type=Path, default=Path("docs/evidence/dpo-r2"))
    args = parser.parse_args()
    print(json.dumps(summarize(args.rollouts, args.pairs, args.cache,
                               args.evidence / "r2_pairs.jsonl", args.evidence / "gold.jsonl"), indent=2))


if __name__ == "__main__":
    main()
