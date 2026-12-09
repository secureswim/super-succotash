"""Portable, reusable teacher-forced scores for the three training objectives."""
import hashlib
import json
from pathlib import Path

import torch

from training.engine import prepass


def key(prompt_ids, completion_ids):
    ids = json.dumps([prompt_ids, completion_ids], separators=(",", ":"))
    return hashlib.sha256(ids.encode()).hexdigest()


def batch_key(row):
    return key(row["prompt_ids"], row["token_ids"])


def score_identity(config, adapter, reference, *, base_model=None):
    fingerprint = hashlib.sha256(b"unquantized-bfloat16\x00")
    fingerprint.update(Path(config).read_bytes())
    if adapter:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            fingerprint.update((Path(adapter) / name).read_bytes())
    fingerprint.update(reference.encode())
    if base_model is not None:
        root = Path(base_model)
        weights = sorted([*root.glob("*.safetensors"), *root.glob("pytorch_model*.bin")])
        if not weights:
            raise ValueError("score caches require the exact local base checkpoint")
        for path in [root / "config.json", *weights]:
            with path.open("rb") as source:
                fingerprint.update(path.name.encode())
                fingerprint.update(hashlib.file_digest(source, "sha256").digest())
    return fingerprint.hexdigest()


def write_cache(model, rows, device, reference_context, same_reference, identity, output):
    model.eval()
    scores = {}
    # Scoring can change with batch width, sequence order and padding.
    for row in rows:
        previous, reference = prepass(model, [row], device, reference_context, same_reference)
        scores[batch_key(row)] = [[old.tolist(), ref.tolist()]
                                  for old, ref in zip(previous[0], reference[0], strict=True)]
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps({"identity": identity, "batches": scores}), encoding="utf-8")
    tmp.replace(path)


def score_batch(cache, row):
    if "batches" in cache:
        return cache["batches"][batch_key(row)]
    return [cache["scores"][key(row["prompt_ids"], ids)] for ids in row["token_ids"]]


def load_cache(path, rows, device, identity, *, legacy_identity=None):
    cache = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = identity if "batches" in cache else legacy_identity
    if cache["identity"] != expected:
        raise ValueError("score cache does not match the BF16 prepass, config, initial adapter, or reference")
    old, reference = [], []
    for row in rows:
        previous, ref = [], []
        try:
            entries = score_batch(cache, row)
        except KeyError as exc:
            raise ValueError(f"score cache lacks the scoring batch for task {row.get('task_id', '?')}") from exc
        for ids, entry in zip(row["token_ids"], entries, strict=True):
            values = [torch.tensor(value, dtype=torch.float32, device=device) for value in entry]
            if any(value.shape != (len(ids),) or not torch.isfinite(value).all() for value in values):
                raise ValueError(f"invalid scores for task {row['task_id']}")
            previous.append(values[0])
            ref.append(values[1])
        old.append(previous)
        reference.append(ref)
    return old, reference
