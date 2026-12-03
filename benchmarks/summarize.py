"""Summarize identical-task sampler runs from their rollout JSONL files."""
import argparse
import json


def summarize(path, bandwidth_gbps=None, weight_bytes=None):
    with open(path, encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    count = sum(len(row["completions"]) for row in rows)
    reward = sum(sum(row["rewards"]) for row in rows)
    tokens = sum(sum(map(len, row["token_ids"])) for row in rows)
    state_sizes = [row["prompt_state_bytes"] for row in rows if "prompt_state_bytes" in row]
    summary = {
        "tasks": [row["task_id"] for row in rows],
        "rollouts_per_hour": 3600 * count / sum(row["total_s"] for row in rows),
        "mean_prefill_tokens": sum(row["prefill_tokens"] for row in rows) / len(rows),
        "decode_tokens_per_second": tokens / sum(row["decode_s"] for row in rows),
        "mean_reward": reward / count,
        "peak_rss_bytes": max(row.get("peak_rss_bytes", 0) for row in rows) or None,
        "mean_serialized_prompt_kv_bytes": sum(state_sizes) / len(state_sizes) if state_sizes else None,
        "mean_prompt_tokens": sum(len(row["prompt_ids"]) for row in rows) / len(rows),
    }
    if bandwidth_gbps and weight_bytes:
        # Approximate one full model-weight read per decode step, amortized
        # across the active streams. KV traffic and compute also cost time.
        steps = sum(
            (max if row["sampler"]["mode"] == "shared" else sum)(map(len, row["token_ids"]))
            for row in rows
        )
        effective_width = tokens / steps
        summary["mean_active_decode_streams"] = effective_width
        summary["weights_only_decode_ceiling_tokens_per_second"] = (
            bandwidth_gbps * 1e9 * effective_width / weight_bytes
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rollouts", nargs="+")
    p.add_argument("--bandwidth-gbps", type=float)
    p.add_argument("--weight-bytes", type=int)
    args = p.parse_args()
    if (args.bandwidth_gbps is None) != (args.weight_bytes is None):
        p.error("supply both measured bandwidth and GGUF weight bytes")
    if args.bandwidth_gbps is not None and (args.bandwidth_gbps <= 0 or args.weight_bytes <= 0):
        p.error("bandwidth and weights must be positive")
    results = {path: summarize(path, args.bandwidth_gbps, args.weight_bytes)
               for path in args.rollouts}
    sequences = [result.pop("tasks") for result in results.values()]
    if any(tasks != sequences[0] for tasks in sequences[1:]):
        p.error("benchmark runs must use identical tasks in identical order")
    print(json.dumps(results, indent=2))
