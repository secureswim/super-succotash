"""Keep sampling CPU shards while independently scheduled GPU updates run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from async_round2.exchange import batch_manifests, digest, lock, policies, policy_path, publish_batch
from async_round2.openssh import OpenSSHExchange
from environment.campus import CHAT_TEMPLATE_DATE, load_lab
from sampler.rollouts import collect


def sync(root, remote, worker, *, pull):
    if remote is None:
        return
    if pull:
        # The adapter and manifest become eligible only after both transfers finish.
        local = root / "policies"
        local.mkdir(exist_ok=True)
        filters = ["--include=[0-9]*/", "--include=policy.json", "--include=adapter.gguf", "--exclude=*"]
        source, target = f"{remote}/policies/", f"{local}/"
    else:
        local = root / "batches"
        local.mkdir(exist_ok=True)
        filters = [f"--include=w{worker}-*/", "--include=batch.json", "--include=rollouts.jsonl", "--exclude=*"]
        source, target = f"{local}/", f"{remote}/batches/"
    subprocess.run(["rsync", "-rt", *filters, "--", source, target], check=True)


def sync_actor(root, args, transport, *, pull):
    if transport is None:
        sync(root, args.remote, args.worker, pull=pull)
    elif pull:
        transport.pull(root)
    else:
        transport.push(root, args.worker)


def run(args):
    root = args.exchange
    transport = None
    if args.remote and (os.name == "nt" or getattr(args, "openssh", False)):
        transport = OpenSSHExchange(args.remote, port=args.ssh_port, identity=args.ssh_identity)
    with lock(root, f"actor-{args.worker}"):
        sqlkit, _ = load_lab(args.lab)
        tasks = [task["task_id"] for task in sqlkit.load_tasks("train")]
        mine = tasks[args.worker::args.workers]
        shards = [mine[i:i + args.tasks_per_shard] for i in range(0, len(mine), args.tasks_per_shard)]
        if not shards:
            raise ValueError("this worker has no training tasks")
        base_sha = digest(args.model)
        existing = batch_manifests(root).values()
        next_sequence = 1 + max((m["sequence"] for m in existing if m["worker"] == args.worker), default=-1)
        sync_actor(root, args, transport, pull=False)
        version_seen = None
        completed = 0
        while args.max_shards is None or completed < args.max_shards:
            sync_actor(root, args, transport, pull=True)
            available = policies(root)
            if not available:
                raise ValueError("initialize the exchange before starting the actor")
            version = max(available)
            policy = available[version]
            adapter = policy_path(root, version) / "adapter.gguf"
            if version != version_seen:
                if policy["base_sha256"] != base_sha or digest(adapter) != policy["adapter_sha256"]:
                    raise ValueError(f"policy {version} does not match the actor's GGUF files")
                version_seen = version
            batch_id = f"w{args.worker}-{next_sequence:09d}"
            seed = args.seed + (next_sequence * args.workers + args.worker) * args.tasks_per_shard
            started_at = time.time()
            with TemporaryDirectory(prefix=".sampling-", dir=root) as directory:
                output = Path(directory) / "rollouts.jsonl"
                collect(SimpleNamespace(
                    sampler=args.sampler, model=args.model, adapter=str(adapter), threads=args.threads,
                    context=args.context, lab=args.lab, split="train",
                    task=shards[next_sequence % len(shards)], limit=None, anchors=args.anchors,
                    few_shot=args.few_shot, hf_tokenizer=args.hf_tokenizer, output=output,
                    seed=seed, mode=args.mode, max_tokens=args.max_tokens, count=8,
                    round=version + 1, quantization=args.quantization,
                    date_string=getattr(args, "date_string", CHAT_TEMPLATE_DATE),
                ))
                publish_batch(root, batch_id, output, version=version, base_sha=base_sha,
                              adapter_sha=policy["adapter_sha256"], started_at=started_at,
                              finished_at=time.time(), worker=args.worker, sequence=next_sequence)
            sync_actor(root, args, transport, pull=False)
            print(json.dumps(dict(batch=batch_id, behavior_version=version)), flush=True)
            next_sequence += 1
            completed += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--remote", help="cluster exchange as user@host:/absolute/path")
    parser.add_argument("--openssh", action="store_true", help="use ssh/scp instead of rsync (default on Windows)")
    parser.add_argument("--ssh-port", type=int)
    parser.add_argument("--ssh-identity")
    parser.add_argument("--date-string", default=CHAT_TEMPLATE_DATE)
    parser.add_argument("--worker", type=int, required=True, help="zero-based worker index")
    parser.add_argument("--workers", type=int, required=True, help="total number of laptop actors")
    parser.add_argument("--tasks-per-shard", type=int, default=4)
    parser.add_argument("--max-shards", type=int)
    parser.add_argument("--sampler", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--hf-tokenizer", required=True)
    parser.add_argument("--lab", default="lab")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--mode", choices=("shared", "naive"), default="shared")
    parser.add_argument("--max-tokens", type=int, choices=range(1, 385), default=384, metavar="1..384")
    parser.add_argument("--quantization", default="Q4_K_M")
    parser.add_argument("--seed", type=int, default=20042)
    parser.add_argument("--anchors")
    parser.add_argument("--few-shot")
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("--worker must be between zero and --workers minus one")
    if args.tasks_per_shard < 1 or (args.max_shards is not None and args.max_shards < 1):
        parser.error("shard sizes and limits must be positive")
    args.remote = args.remote.rstrip("/") if args.remote else None
    run(args)


if __name__ == "__main__":
    main()
