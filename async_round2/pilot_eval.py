"""Compare the starting and final async policies on a fixed held-out pilot."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from async_round2.exchange import digest, policies, policy_path, read_json, write_json
from async_round2.openssh import OpenSSHExchange
from environment.campus import load_lab
from evaluation.pass_at_k import evaluate
from training.data import load_groups


def select_tasks(task_ids, count):
    if not 1 <= count <= len(task_ids):
        raise ValueError(f"choose between 1 and {len(task_ids)} held-out tasks")
    return [task_ids[(2 * index + 1) * len(task_ids) // (2 * count)] for index in range(count)]


def run(args):
    exchange = OpenSSHExchange(args.remote, port=args.ssh_port, identity=args.ssh_identity)
    exchange.pull(args.exchange)
    registry = policies(args.exchange)
    training = read_json(args.training_report)
    final_version = training["latest_version"]
    if final_version != 2 or final_version not in registry:
        raise ValueError("the two pilot updates must publish before evaluation")
    base_sha = digest(args.model)
    sqlkit, _ = load_lab(args.lab)
    tasks = select_tasks([row["task_id"] for row in sqlkit.load_tasks("heldout")], args.tasks)
    output = args.exchange / "heldout"
    output.mkdir(exist_ok=True)
    seeds = [1000042, 1010042]
    results = {}
    reference = {}
    for version in (0, final_version):
        checkpoint = registry[version]
        adapter = policy_path(args.exchange, version) / "adapter.gguf"
        adapter_sha = digest(adapter)
        if base_sha != checkpoint["base_sha256"] or adapter_sha != checkpoint["adapter_sha256"]:
            raise ValueError(f"policy {version} did not match its recorded hashes")
        waves = []
        for index, seed in enumerate(seeds, start=1):
            path = output / f"policy-{version}-wave{index}.jsonl"
            if not path.exists():
                cmd = [sys.executable, "-m", "sampler.rollouts", "--sampler", args.sampler,
                       "--model", args.model, "--adapter", str(adapter), "--threads", "3",
                       "--context", "4096", "collect", "--lab", args.lab, "--split", "heldout",
                       "--hf-tokenizer", args.hf_tokenizer, "--date-string", "26 Jul 2024",
                       "--seed", str(seed), "--count", "8", "--max-tokens", "384",
                       "--output", str(path)]
                for task in tasks:
                    cmd.extend(["--task", task])
                subprocess.run(cmd, check=True)
            rows = load_groups(path)
            for row in rows:
                settings = row["sampler"]
                if (settings["sha256"], settings["adapter_sha256"]) != (base_sha, adapter_sha):
                    raise ValueError(f"{path} has a different checkpoint")
                key = index, row["task_id"]
                protocol = {k: v for k, v in settings.items() if k != "adapter_sha256"}
                sample = row["prompt_ids"], row["max_tokens"], protocol
                if reference.setdefault(key, sample) != sample:
                    raise ValueError(f"evaluation settings changed across policies for {key}")
            waves.append(rows)
        results[str(version)] = {
            "adapter_sha256": adapter_sha,
            **evaluate(waves, tasks),
            "correct": sum(sum(row["rewards"]) for wave in waves for row in wave),
        }
    report = {
        "evaluation_tasks": tasks, "samples_per_task_per_policy": 16, "seed_bases": seeds,
        "base_sha256": base_sha, "starting_policy_version": 0,
        "final_policy_version": final_version, "metrics_by_policy": results,
        "training": training,
    }
    path = args.exchange / "pilot-end-to-end.json"
    write_json(path, report)
    print(json.dumps(results, indent=2))
    print(f"End-to-end report: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--ssh-port", type=int, required=True)
    parser.add_argument("--ssh-identity", required=True)
    parser.add_argument("--sampler", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--hf-tokenizer", required=True)
    parser.add_argument("--lab", required=True)
    parser.add_argument("--tasks", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
