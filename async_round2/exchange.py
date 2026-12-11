"""Immutable policy and rollout directories shared by actors and trainer."""
import os
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from training.data import load_groups

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def lock(root, name):
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".{name}.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Cannot acquire {name} lock in {root}") from error
        yield


@contextmanager
def publish_to(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".partial-", dir=destination.parent) as directory:
        staging = Path(directory)
        yield staging
        staging.chmod(destination.parent.stat().st_mode & 0o777)
        staging.rename(destination)


def policy_path(root, version):
    return root / "policies" / f"{version:06d}"


def policies(root):
    return {
        int(path.parent.name): read_json(path)
        for path in sorted((root / "policies").glob("[0-9]*/policy.json"))
        if path.parent.name.isdecimal() and (path.parent / "adapter.gguf").is_file()
    }


def batch_manifests(root):
    return {
        path.parent.name: read_json(path)
        for path in (root / "batches").glob("*/batch.json")
        if not path.parent.name.startswith(".") and (path.parent / "rollouts.jsonl").is_file()
    }


def rollout_groups(path, base_sha, adapter_sha):
    rows = load_groups(path)
    for row in rows:
        settings = row["sampler"]
        if settings["sha256"] != base_sha or settings.get("adapter_sha256") != adapter_sha:
            raise ValueError(f"{path}: {row['task_id']} was sampled with a different model or adapter")
        if len(row["token_ids"]) != 8 or settings["count"] != 8:
            raise ValueError(f"{path}: each training task must have eight completions")
        if any(settings[key] != value for key, value in {
            "temperature": 1, "top_k": 0, "top_p": 1, "min_p": 0, "repeat_penalty": 1,
        }.items()):
            raise ValueError(f"{path}: sampling settings differ from the assignment")
    return rows


def publish_batch(root, batch_id, source, *, version, base_sha, adapter_sha,
                  started_at, finished_at, worker=None, sequence=None):
    destination = root / "batches" / batch_id
    rows = rollout_groups(source, base_sha, adapter_sha)
    payload_sha = digest(source)
    info = dict(version=version, groups=len(rows), rollout_sha256=payload_sha,
                started_at=started_at, finished_at=finished_at, worker=worker, sequence=sequence)
    with publish_to(destination) as staging:
        Path(source).replace(staging / "rollouts.jsonl")
        write_json(staging / "batch.json", info)
