"""Collect verified fresh training groups in independently restartable chunks."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from sampler.rollouts import checksum
from training.data import load_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("round0", "sampler", "model", "adapter", "tokenizer", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--lab", default="lab")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=100042)
    args = parser.parse_args()
    source = load_groups(args.round0)
    model_sha, adapter_sha = checksum(args.model), checksum(args.adapter)
    if (len({row["task_id"] for row in source}) != len(source)
            or any(row["sampler"]["sha256"] != model_sha for row in source)):
        raise ValueError("Round 0 rows must use the same base and have distinct tasks")
    if any(args.seed <= row["sampler"]["seed"] < args.seed + len(source) for row in source):
        raise ValueError("fresh and stale seed ranges overlap")
    dates = {re.search(r"^Today Date: (.+)$", row["prompt_text"], re.MULTILINE).group(1).strip()
             for row in source}
    if len(dates) != 1:
        raise ValueError("expected a single Round 0 prompt date")
    date = dates.pop()
    output = Path(args.output)
    chunks = output.with_suffix(".chunks")
    chunks.mkdir(parents=True, exist_ok=True)
    rows = []
    for start in range(0, len(source), 8):
        batch = source[start:start + 8]
        seed = args.seed + start
        path = chunks / f"{start:03d}.jsonl"
        pending = path.with_suffix(".pending.jsonl")
        command = [sys.executable, "-m", "sampler.rollouts",
                   "--sampler", args.sampler, "--model", args.model, "--adapter", args.adapter,
                   "--threads", str(args.threads), "collect", "--lab", args.lab,
                   "--hf-tokenizer", args.tokenizer, "--date-string", date,
                   "--split", "train", "--round", "1", "--seed", str(seed),
                   "--output", str(pending)]
        for row in batch:
            command.extend(("--task", row["task_id"]))
        if not path.exists() and not pending.exists():
            with path.with_suffix(".log").open("ab") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        found = load_groups(path if path.exists() else pending)
        for index, (before, after) in enumerate(zip(batch, found, strict=True)):
            expected = dict(sha256=model_sha, adapter_sha256=adapter_sha, count=8, round=1,
                            seed=seed + index, mode="shared", pruning=False, date_string=date,
                            context=4096, temperature=1, top_k=0, top_p=1, min_p=0, repeat_penalty=1)
            if (any(after["sampler"].get(k) != v for k, v in expected.items())
                    or after["task_id"] != before["task_id"] or after["prompt_ids"] != before["prompt_ids"]
                    or after["max_tokens"] != 384 or len(after["rewards"]) != 8
                    or any(x not in (0, 1) for x in after["rewards"])):
                raise ValueError(f"fresh task, prompt, sampling or seed mismatched in {path}")
        if not path.exists():
            pending.replace(path)
        rows.extend(found)
        print(f"Verified fresh groups: {len(rows)}/{len(source)}", flush=True)
    temporary = output.with_suffix(".jsonl.partial")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(output)


if __name__ == "__main__":
    main()
