"""Compare prompt and tier choices using matched training-only rollouts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random
import subprocess
import sys

from transformers import AutoTokenizer

from environment.campus import CHAT_TEMPLATE_DATE, load_lab


def cohorts(tasks):
    rng = random.Random(92026)
    standard, retuned = set(), set()
    for tier, standard_count, retuned_count in zip(range(1, 5), (8, 9, 11, 12), (12, 13, 10, 5), strict=True):
        by_template = {}
        for task in tasks:
            if task["tier"] == tier:
                by_template.setdefault(task["template_id"], []).append(task["task_id"])
        if len(by_template) > standard_count:
            raise ValueError(f"standard cohort cannot cover every tier-{tier} template")
        first = [rng.choice(ids) for ids in by_template.values()]
        rng.shuffle(first)
        rest = [task_id for ids in by_template.values() for task_id in ids if task_id not in first]
        rng.shuffle(rest)
        order = first + rest
        standard.update(order[:standard_count])
        retuned.update(order[:retuned_count])
    if len(standard) != 40 or len(retuned) != 40:
        raise ValueError("the training split has insufficient tasks for these tier mixes")
    return {"standard": standard, "retuned": retuned}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check_context(sqlkit, tasks, snapshot, examples, context):
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    largest = {"zero-shot": 0, "few-shot": 0}
    for task in tasks:
        messages = sqlkit.render_prompt(task)
        for arm in largest:
            if arm == "few-shot":
                header, question = messages[1]["content"].rsplit("\n\nQuestion: ", 1)
                messages[1]["content"] = f"{header}\n\n{examples}\n\nQuestion: {question}"
            length = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                       date_string=CHAT_TEMPLATE_DATE))
            largest[arm] = max(largest[arm], length)
    for arm, tokens in largest.items():
        required = tokens + 8 * 384
        print(f"{arm}: max prompt {tokens}, total KV bound {required}/{context}", flush=True)
        if required > context:
            raise ValueError(f"raise --context to at least {required} for {arm}")


def collect_chunk(args, arm, start, task_ids):
    path = args.output / f"{arm}-{start:03d}.jsonl"
    command = [sys.executable, "-m", "sampler.rollouts", "--sampler", args.sampler,
               "--model", args.model, "--threads", str(args.threads), "--context", str(args.context),
               "collect", "--lab", str(args.lab), "--hf-tokenizer", args.hf_tokenizer,
               "--split", "train", "--count", "8", "--max-tokens", "384",
               "--seed", str(300042 + start), "--output", str(path)]
    if arm == "few-shot":
        command.extend(("--few-shot", str(args.few_shot)))
    for task_id in task_ids:
        command.extend(("--task", task_id))
    with path.with_suffix(".log").open("xb") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = read_rows(path)
    if [row["task_id"] for row in rows] != task_ids or any(
        row["sampler"]["seed"] != 300042 + start + index or len(row["rewards"]) != 8
        for index, row in enumerate(rows)
    ):
        raise ValueError(f"unexpected tasks, seeds, or sample count in {path}")
    print(f"{arm}: completed {len(rows)} tasks starting at {start}", flush=True)
    return arm, rows


def summarize(args, arm, name, rows, tiers):
    target = args.output / f"{arm}-{name}.jsonl"
    with target.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    pairs_file = target.with_name(target.stem + "-pairs.jsonl")
    with target.with_name(target.stem + "-mining.log").open("xb") as log:
        subprocess.run([sys.executable, "tools/mine_pairs.py", "--env", "solutions/sql_env.py",
                        "--split", "train", "--rollouts", str(target), "--out", str(pairs_file)],
                       cwd=args.lab, stdout=log, stderr=subprocess.STDOUT, check=True)
    by_task = Counter(row["task_id"] for row in read_rows(pairs_file))
    for tier in ("all", 1, 2, 3, 4):
        group = [row for row in rows if tier == "all" or tiers[row["task_id"]] == tier]
        counts = [sum(row["rewards"]) for row in group]
        yield dict(arm=arm, mix=name, tier=tier, tasks=len(group), zero_groups=counts.count(0),
                   zero_fraction=counts.count(0) / len(group),
                   uniform_fraction=(counts.count(0) + counts.count(8)) / len(group),
                   mean_reward=sum(counts) / (8 * len(group)),
                   pairs=sum(by_task[row["task_id"]] for row in group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sampler", "model", "hf-tokenizer"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lab", type=Path, default=Path("lab"))
    parser.add_argument("--few-shot", type=Path, default=Path("configs/campus_few_shot.md"))
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir()
    sqlkit, _ = load_lab(args.lab)
    tasks = sqlkit.load_tasks("train")
    tiers = {task["task_id"]: task["tier"] for task in tasks}
    mixes = cohorts(tasks)
    task_ids = [task_id for task_id in tiers if any(task_id in mix for mix in mixes.values())]
    with (args.output / "plan.json").open("x", encoding="utf-8") as out:
        json.dump({"mixes": {name: sorted(mix) for name, mix in mixes.items()},
                   "seeds": {task_id: 300042 + index for index, task_id in enumerate(task_ids)}}, out, indent=2)
    examples = args.few_shot.read_bytes().decode("utf-8").strip()
    check_context(sqlkit, tasks, args.hf_tokenizer, examples, args.context)
    arms = {"zero-shot": [], "few-shot": []}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(collect_chunk, args, arm, index, task_ids[index:index + 4])
                for index in range(0, len(task_ids), 4) for arm in arms]
        for job in jobs:
            arm, rows = job.result()
            arms[arm].extend(rows)
    summaries = [summary for arm, rows in arms.items() for name, mix in mixes.items()
                 for summary in summarize(args, arm, name, [row for row in rows if row["task_id"] in mix], tiers)]
    with (args.output / "summary.csv").open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    print(args.output / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
