"""Preserve sampled token boundaries when turning rollout groups into training batches."""
import json
import math


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_groups(path):
    groups = read_jsonl(path)
    if not groups:
        raise ValueError("empty rollout file")
    for row in groups:
        if not row["prompt_ids"]:
            raise ValueError("empty prompt")
        for ids, logps, _, reward in zip(row["token_ids"], row["behavior_logprobs"],
                                          row["completions"], row["rewards"], strict=True):
            if not ids or len(ids) != len(logps) or not all(map(math.isfinite, logps)):
                raise ValueError(f"invalid sampled tokens for {row['task_id']}")
            if not math.isfinite(reward):
                raise ValueError(f"invalid reward for {row['task_id']}")
    return groups


def filter_policy_groups(rows):
    """Keep groups with nonzero reward variance before policy-gradient training."""
    kept = [row for row in rows if len(set(row["rewards"])) > 1]
    print(f"Policy-gradient calibration: kept {len(kept)} groups, dropped {len(rows) - len(kept)}", flush=True)
    return kept


def dpo_batches(groups, pair_path):
    if len({row["task_id"] for row in groups}) != len(groups):
        raise ValueError("DPO pairs require one rollout group per task")
    by_task = {row["task_id"]: row for row in groups}
    for pair in read_jsonl(pair_path):
        row = by_task[pair["task_id"]]
        indices = [row["completions"].index(pair[key][0]["content"]) for key in ("chosen", "rejected")]
        yield dict(row, **{k: [row[k][i] for i in indices] for k in
                           ("completions", "token_ids", "behavior_logprobs", "rewards")})
