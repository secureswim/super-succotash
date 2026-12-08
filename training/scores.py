"""Portable, reusable teacher-forced scores for the three training objectives."""
import hashlib
import json
from pathlib import Path

import torch

from training.engine import prepass


def key(prompt_ids, completion_ids):
    ids = json.dumps([prompt_ids, completion_ids], separators=(",", ":"))
    return hashlib.sha256(ids.encode()).hexdigest()


def score_identity(config, adapter, reference):
    fingerprint = hashlib.sha256(b"unquantized-bfloat16\x00")
    fingerprint.update(Path(config).read_bytes())
    if adapter:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            fingerprint.update((Path(adapter) / name).read_bytes())
    fingerprint.update(reference.encode())
    return fingerprint.hexdigest()


def write_cache(model, rows, device, reference_context, same_reference, identity, output):
    model.eval()
    scores = {}
    # Stream scores to host memory and deduplicate token-identical examples.
    for row in rows:
        previous, reference = prepass(model, [row], device, reference_context, same_reference)
        for ids, old, ref in zip(row["token_ids"], previous[0], reference[0], strict=True):
            scores[key(row["prompt_ids"], ids)] = [old.tolist(), ref.tolist()]
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps({"identity": identity, "scores": scores}), encoding="utf-8")
    tmp.replace(path)


def load_cache(path, rows, device, identity):
    cache = json.loads(Path(path).read_text(encoding="utf-8"))
    if cache["identity"] != identity:
        raise ValueError("score cache does not match the BF16 prepass, config, initial adapter, or reference")
    old, reference = [], []
    for row in rows:
        previous, ref = [], []
        for ids in row["token_ids"]:
            entry = cache["scores"].get(key(row["prompt_ids"], ids))
            if entry is None:
                raise ValueError(f"score cache lacks tokens for task {row['task_id']}")
            values = [torch.tensor(value, dtype=torch.float32, device=device) for value in entry]
            if any(value.shape != (len(ids),) or not torch.isfinite(value).all() for value in values):
                raise ValueError(f"invalid scores for task {row['task_id']}")
            previous.append(values[0])
            ref.append(values[1])
        old.append(previous)
        reference.append(ref)
    return old, reference
