"""Evaluate a held-out rollout file or combine independently seeded waves."""
import argparse
import math

from environment.campus import load_lab
from training.data import load_groups


def pass_at_k(samples, correct, k):
    if not 1 <= k <= samples or not 0 <= correct <= samples:
        raise ValueError("invalid sample count, success count, or k")
    return 1 - math.comb(samples - correct, k) / math.comb(samples, k)


def evaluate(waves, tasks, expected_samples=16):
    scores = {task: [] for task in tasks}
    seeds = set()
    checkpoint = None
    protocol = None
    prompts = {}
    if len(waves) != 2 or expected_samples % 2:
        raise ValueError("expected two equally sized held-out waves")
    for wave in waves:
        if len(wave) != len(scores) or {r["task_id"] for r in wave} != set(scores):
            raise ValueError("every wave must cover each held-out task once")
        for row in wave:
            settings = row["sampler"]
            identity = settings["sha256"], settings.get("adapter_sha256")
            if checkpoint is None:
                checkpoint = identity
            if checkpoint != identity:
                raise ValueError("waves must use the same model and adapter")
            config = tuple(settings.get(k) for k in (
                "quantization", "temperature", "top_k", "top_p", "min_p", "repeat_penalty",
                "mode", "context", "pruning", "few_shot_sha256", "prompt_source", "date_string"
            )) + (row.get("max_tokens"),)
            if protocol is None:
                protocol = config
            if protocol != config:
                raise ValueError("held-out rows use different sampling or prompt settings")
            task = row["task_id"]
            prompt = row.get("prompt_ids")
            if prompts.setdefault(task, prompt) != prompt:
                raise ValueError(f"prompt tokens changed between waves for task {task}")
            identity = row["task_id"], settings["seed"]
            if identity in seeds:
                raise ValueError("duplicate seed for this task")
            seeds.add(identity)
            reward = row["rewards"]
            if len(reward) != expected_samples // 2 or any(x not in (0, 1) for x in reward):
                raise ValueError("expected equal waves of binary rewards")
            scores[task].extend(reward)
    if not scores or any(len(samples) != expected_samples for samples in scores.values()):
        raise ValueError(f"expected {expected_samples} samples for each held-out task")
    return {f"pass@{k}": sum(pass_at_k(len(rewards), sum(r == 1 for r in rewards), k)
                             for rewards in scores.values()) / len(scores) for k in (1, 8)}


def main():
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rollouts", nargs="+")
    p.add_argument("--lab", default="lab")
    args = p.parse_args()
    sqlkit, _ = load_lab(args.lab)
    tasks = [task["task_id"] for task in sqlkit.load_tasks("heldout")]
    print(json.dumps(evaluate([load_groups(path) for path in args.rollouts], tasks), indent=2))


if __name__ == "__main__":
    main()
