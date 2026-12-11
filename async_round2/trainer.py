"""Train one corrected B2 update from the completed rollout queue."""
import argparse
from collections import defaultdict
import gc
from itertools import islice
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from async_round2.exchange import (
    batch_manifests, digest, lock, policies, policy_path, publish_batch, publish_to,
    read_json, rollout_groups, write_json,
)


def copy_adapter(source, destination):
    destination.mkdir()
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copyfile(source / name, destination / name)


def initialize(args):
    root = args.exchange
    with lock(root, "trainer"):
        if policy_path(root, 0).exists():
            raise ValueError(f"{root} already has an initial policy")
        with publish_to(policy_path(root, 0)) as staging:
            copy_adapter(args.adapter, staging / "adapter")
            shutil.copyfile(args.gguf, staging / "adapter.gguf")
            write_json(staging / "policy.json", dict(
                base_sha256=args.base_sha256.lower(), adapter_sha256=digest(staging / "adapter.gguf"),
                published_at=time.time(),
            ))
        (root / "batches").mkdir(exist_ok=True)


def enqueue(args):
    registry = policies(args.exchange)
    if not registry or (args.version != -1 and args.version not in registry):
        raise ValueError("initialize the exchange and specify a published policy version or -1 for base")
    base_sha = registry[0]["base_sha256"]
    adapter_sha = registry[args.version]["adapter_sha256"] if args.version >= 0 else None
    with lock(args.exchange, "enqueue"):
        for source in args.rollouts:
            with TemporaryDirectory(prefix=".import-", dir=args.exchange) as directory:
                copy = Path(directory) / "rollouts.jsonl"
                if args.limit is None:
                    shutil.copyfile(source, copy)
                else:
                    with source.open(encoding="utf-8") as stream, copy.open("w", encoding="utf-8") as output:
                        output.writelines(islice((line for line in stream if line.strip()), args.limit))
                batch_id = f"seed-{args.version}-{digest(copy)}"
                if (args.exchange / "batches" / batch_id).exists():
                    continue
                now = time.time()
                publish_batch(args.exchange, batch_id, copy, version=args.version, base_sha=base_sha,
                              adapter_sha=adapter_sha, started_at=None, finished_at=now)
            print(batch_id, flush=True)


def ready_groups(root, registry, manifests, limit):
    consumed = {}
    for policy in registry.values():
        for record in policy.get("batches", ()):
            consumed[record["batch"]] = record["stop"]
    version = max(registry)
    batches = []
    for batch, info in sorted(manifests.items(), key=lambda item: (item[1]["finished_at"], item[0])):
        start = consumed.get(batch, 0)
        if start == info["groups"]:
            continue
        behavior = info["version"]
        if behavior != -1 and behavior not in registry:
            raise ValueError(f"{batch}: unknown behavior policy {behavior}")
        path = root / "batches" / batch / "rollouts.jsonl"
        if digest(path) != info["rollout_sha256"]:
            raise ValueError(f"{batch}: rollout checksum mismatch")
        rows = rollout_groups(path, registry[0]["base_sha256"],
                              registry[behavior]["adapter_sha256"] if behavior >= 0 else None)
        if len(rows) != info["groups"] or not 0 <= start < len(rows):
            raise ValueError(f"{batch}: inconsistent rollout group count")
        stop = min(start + limit, len(rows))
        record = dict(batch=batch, start=start, stop=stop, behavior_version=behavior,
                      lag=version - behavior)
        batches.append((record, rows[start:stop]))
        limit -= stop - start
        if limit == 0:
            break
    return batches


def load_model(config_path, adapter, device, *, scoring):
    from bhaskera.config import load_config
    from bhaskera.models import build_model
    from peft import set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    import torch

    config = load_config(str(config_path))
    if scoring:
        config.model.dtype = "bfloat16"
        config.model.quantization = "none"
    model, _ = build_model(config, device)
    if scoring and (getattr(model, "is_loaded_in_4bit", False)
                    or getattr(model, "is_loaded_in_8bit", False)
                    or model.get_input_embeddings().weight.dtype != torch.bfloat16):
        raise ValueError("the scoring prepass requires unquantized BF16 base weights")
    weights = load_peft_weights(str(adapter), device=str(device))
    loaded = set_peft_model_state_dict(model, weights)
    if loaded.unexpected_keys or any("lora_" in name for name in loaded.missing_keys):
        raise ValueError("adapter does not match configured LoRA modules")
    return model.eval()


def optimize(model, rows, scores, optimizer, epochs, cap, device):
    import torch
    from training.engine import completion_logprobs
    from training.losses import policy_gradient

    old, reference = scores
    for epoch in range(epochs):
        for step, (row, previous, ref) in enumerate(zip(rows, old, reference, strict=True)):
            current = completion_logprobs(model, row, device)
            behavior = [torch.tensor(lp, device=device) for lp in row["behavior_logprobs"]]
            rewards = torch.tensor(row["rewards"], dtype=torch.float32, device=device)
            loss, metrics = policy_gradient(current, previous, behavior, ref, rewards, cap=cap)
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite loss for task {row['task_id']}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            yield dict(epoch=epoch, step=step, task=row["task_id"], loss=loss.item(), **metrics)


def train_update(args, parent, staging, batches, *, device_name="cuda"):
    import torch
    from evaluation.off_policy import summarize
    from training.scores import load_cache, score_identity, write_cache

    device = torch.device(device_name)
    torch.manual_seed(42)
    previous_adapter = parent / "adapter"
    rows = [row for _, group in batches for row in group]
    cache_path = staging / "scores.json"
    identity = score_identity(args.config, previous_adapter, "base")
    model = load_model(args.config, previous_adapter, device, scoring=True)
    write_cache(model, rows, device, model.disable_adapter, False, identity, cache_path)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cache = read_json(cache_path)["batches"]
    by_lag = defaultdict(list)
    for record, group in batches:
        record.update(summarize(group, None, args.cap, batches=cache))
        by_lag[record["lag"]].extend(group)
    lag_metrics = [dict(lag=lag, **summarize(group, None, args.cap, batches=cache))
                   for lag, group in sorted(by_lag.items())]
    del cache

    model = load_model(args.config, previous_adapter, device, scoring=False)
    scores = load_cache(cache_path, rows, device, identity)
    cache_path.unlink()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    if (parent / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(parent / "optimizer.pt", map_location="cpu", weights_only=True))
    with (staging / "train.jsonl").open("w", encoding="utf-8") as stream:
        training_started = time.time()
        for metrics in optimize(model, rows, scores, optimizer, args.epochs, args.cap, device):
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")
        training_finished = time.time()
    model.save_pretrained(staging / "adapter")
    torch.save(optimizer.state_dict(), staging / "optimizer.pt")
    return dict(training_started=training_started, training_finished=training_finished,
                optimizer_steps=len(rows) * args.epochs, ess_by_lag=lag_metrics)


def update(args):
    root = args.exchange
    with lock(root, "trainer"):
        started = time.time()
        registry = policies(root)
        if not registry:
            raise ValueError("initialize the exchange before training")
        version = max(registry)
        settings = dict(config_sha256=digest(args.config), lr=args.lr, cap=args.cap)
        if version > 0 and registry[version]["settings"] != settings:
            raise ValueError("reuse the initial training config, learning rate and cap for this exchange")
        batches = ready_groups(root, registry, batch_manifests(root), args.max_groups)
        if not batches:
            print(json.dumps(dict(status="skipped", reason="no completed unused groups",
                                  at=started, slurm_job=os.getenv("SLURM_JOB_ID"))), flush=True)
            return
        parent = policy_path(root, version)
        with publish_to(policy_path(root, version + 1)) as staging:
            result = train_update(args, parent, staging, batches)
            subprocess.run([sys.executable, str(args.converter), "--base", str(args.hf_base),
                            "--outfile", str(staging / "adapter.gguf"), str(staging / "adapter")],
                           check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            info = dict(
                base_sha256=registry[0]["base_sha256"], adapter_sha256=digest(staging / "adapter.gguf"),
                parent_version=version, started_at=started, published_at=time.time(),
                slurm_job=os.getenv("SLURM_JOB_ID"), settings=settings,
                batches=[record for record, _ in batches], **result,
            )
            write_json(staging / "policy.json", info)
        print(json.dumps(dict(status="published", version=version + 1, **info)), flush=True)


def summarize_run(root, registry):
    updates = {version: info for version, info in registry.items() if version > 0}
    manifests = batch_manifests(root)
    overlaps = {}
    for batch, info in manifests.items():
        if info["started_at"] is not None:
            versions = [version for version, update in updates.items()
                        if max(info["started_at"], update["training_started"])
                        < min(info["finished_at"], update["training_finished"])]
            if versions:
                overlaps[batch] = versions
    for info in updates.values():
        for record in info["batches"]:
            record["overlapped_updates"] = overlaps.get(record["batch"], [])
    local_batches = [info for info in manifests.values() if info["started_at"] is not None]
    elapsed = None
    if updates:
        started = min(info["started_at"] for info in [*updates.values(), *local_batches])
        elapsed = registry[max(registry)]["published_at"] - started
    return dict(latest_version=max(registry), elapsed_to_final_checkpoint_seconds=elapsed,
                optimizer_steps=sum(info["optimizer_steps"] for info in updates.values()),
                batches_sampled_while_training=overlaps, updates=updates)


def report(args):
    registry = policies(args.exchange)
    if not registry:
        raise ValueError("initialize the exchange before reporting")
    print(json.dumps(summarize_run(args.exchange, registry), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="publish the existing Round 1 adapter as version 0")
    init.add_argument("--adapter", type=Path, required=True)
    init.add_argument("--gguf", type=Path, required=True)
    init.add_argument("--base-sha256", required=True)
    seed = commands.add_parser("enqueue", help="import existing rollouts as initial training data")
    seed.add_argument("--version", type=int, required=True, help="-1 for base, 0 for Round 1")
    seed.add_argument("--limit", type=int, help="take only the first N task groups from each file")
    seed.add_argument("rollouts", type=Path, nargs="+")
    step = commands.add_parser("update", help="take one snapshot of the ready queue and update")
    step.add_argument("--config", type=Path, required=True)
    step.add_argument("--converter", type=Path, required=True)
    step.add_argument("--hf-base", type=Path, required=True)
    step.add_argument("--max-groups", type=int, required=True)
    step.add_argument("--epochs", type=int, default=1)
    step.add_argument("--lr", type=float, default=2e-5)
    step.add_argument("--cap", type=float, default=2.0)
    summary = commands.add_parser("report", help="print consumption, lag and ESS as JSON")
    for command in (init, seed, step, summary):
        command.add_argument("--exchange", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "init" and (len(args.base_sha256) != 64
                                   or any(char not in "0123456789abcdef" for char in args.base_sha256.lower())):
        init.error("--base-sha256 must be a 64-character SHA-256 digest")
    if args.command == "update" and (min(args.max_groups, args.epochs) < 1
                                     or any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.cap))):
        step.error("max groups, epochs, learning rate and cap must be positive")
    if args.command == "enqueue" and args.limit is not None and args.limit < 1:
        seed.error("--limit must be positive")
    {"init": initialize, "enqueue": enqueue, "update": update, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
