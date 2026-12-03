"""Summarize identical-task sampler runs from their rollout JSONL files."""
import argparse
import json


def summarize(path):
    with open(path, encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    count = sum(len(row["completions"]) for row in rows)
    reward = sum(sum(row["rewards"]) for row in rows)
    tokens = sum(sum(map(len, row["token_ids"])) for row in rows)
    state_sizes = [row["prompt_state_bytes"] for row in rows if "prompt_state_bytes" in row]
    return {
        "tasks": [row["task_id"] for row in rows],
        "rollouts_per_hour": 3600 * count / sum(row["total_s"] for row in rows),
        "mean_prefill_tokens": sum(row["prefill_tokens"] for row in rows) / len(rows),
        "decode_tokens_per_second": tokens / sum(row["decode_s"] for row in rows),
        "mean_reward": reward / count,
        "peak_rss_bytes": max(row.get("peak_rss_bytes", 0) for row in rows) or None,
        "mean_serialized_prompt_kv_bytes": sum(state_sizes) / len(state_sizes) if state_sizes else None,
        "mean_prompt_tokens": sum(len(row["prompt_ids"]) for row in rows) / len(rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rollouts", nargs="+")
    args = p.parse_args()
    results = {path: summarize(path) for path in args.rollouts}
    sequences = [result.pop("tasks") for result in results.values()]
    if any(tasks != sequences[0] for tasks in sequences[1:]):
        p.error("benchmark runs must use identical tasks in identical order")
    print(json.dumps(results, indent=2))
