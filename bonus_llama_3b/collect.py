"""Collect round-0 Llama 3.2 3B Instruct rollouts on the campus SQL train split."""

import argparse
import json
from pathlib import Path
import time

from transformers import AutoTokenizer

from environment.campus import load_lab
from sampler.rollouts import check, checksum, worker
from training.data import load_groups


HERE = Path(__file__).resolve().parent
TASK_COUNT = 212
COMPLETION_COUNT = 8
MAX_TOKENS = 384
DATE_STRING = "26 Jul 2024"


def collect(args):
    sqlkit, verifier = load_lab(args.lab)
    tasks = list(sqlkit.load_tasks("train"))
    if len(tasks) != TASK_COUNT or len({task["task_id"] for task in tasks}) != TASK_COUNT:
        raise ValueError(f"expected {TASK_COUNT} distinct campus SQL train tasks, found {len(tasks)} rows")
    if args.pilot:
        tasks = tasks[:3]

    tokenizer = AutoTokenizer.from_pretrained(HERE / "models/hf", local_files_only=True)
    prompts = []
    for task in tasks:
        messages = sqlkit.render_prompt(task)
        template = dict(add_generation_prompt=True, date_string=DATE_STRING)
        prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **template)
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, **template)
        if not prompt_ids or len(prompt_ids) + COMPLETION_COUNT * MAX_TOKENS > args.context:
            raise ValueError(f"prompt exceeds sampler capacity for {task['task_id']}")
        prompts.append((messages, prompt_ids, prompt_text))

    model_name = Path(args.model).name
    settings = dict(
        model=model_name, sha256=checksum(args.model), adapter_sha256=None,
        quantization="Q4_K_M", temperature=1, top_k=0, top_p=1, min_p=0,
        repeat_penalty=1, round=0, mode="shared", count=COMPLETION_COUNT,
        threads=args.threads, context=args.context, pruning=False, prompt_source="hf",
        date_string=DATE_STRING,
    )
    output = HERE / "results" / ("pilot.jsonl" if args.pilot else "round0.jsonl")
    partial = output.with_suffix(".jsonl.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"move the existing rollout file before starting another run: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    with partial.open("x", encoding="utf-8") as stream, worker(args) as request:
        for index, (task, prompt) in enumerate(zip(tasks, prompts, strict=True)):
            messages, prompt_ids, prompt_text = prompt
            seed = args.seed + index
            result = request(dict(
                messages=messages, prompt_ids=prompt_ids, prompt_text=prompt_text,
                seed=seed, mode=settings["mode"], max_tokens=MAX_TOKENS, count=COMPLETION_COUNT,
            ))
            answers = result.pop("answers")
            if len(answers) != COMPLETION_COUNT or result["prompt_ids"] != prompt_ids:
                raise ValueError(f"sampler response mismatch for {task['task_id']}")

            score_start = time.perf_counter()
            completions = [answer["text"] for answer in answers]
            rewards = [verifier.reward(text, task)[0] for text in completions]
            result["score_s"] = time.perf_counter() - score_start
            row = dict(
                task_id=task["task_id"], model=model_name, temperature=1.0,
                max_tokens=MAX_TOKENS, completions=completions, rewards=rewards,
                token_ids=[answer["ids"] for answer in answers],
                behavior_logprobs=[answer["logprobs"] for answer in answers],
                messages=messages, sampler=dict(settings, seed=seed), **result,
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            elapsed = time.perf_counter() - start
            remaining = elapsed * (len(tasks) - index - 1) / (index + 1)
            print(f"{index + 1}/{len(tasks)} {task['task_id']} | {remaining / 60:.1f} min remaining", flush=True)

    rows = load_groups(partial)
    if len(rows) != len(tasks) or any(len(row["completions"]) != COMPLETION_COUNT for row in rows):
        raise ValueError("incomplete rollout file")
    args.rollouts = partial
    args.check_count = 20
    check(args)
    partial.replace(output)
    print(f"Wrote {len(rows)} prompts and {len(rows) * COMPLETION_COUNT} completions to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, default=HERE / "lab")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", action="store_true", help="collect and replay the first three prompts")
    parser.set_defaults(
        sampler=HERE / "build/sampler/ldls_sampler",
        model=HERE / "models/llama-3.2-3b-instruct-q4_k_m.gguf",
        adapter=None,
    )
    args = parser.parse_args()
    if not (args.lab / "env/sqlkit.py").is_file() or not (args.lab / "solutions/sql_env.py").is_file():
        parser.error(f"expected the Lecture 27 campus SQL lab at {args.lab}; use --lab to set its path")
    collect(args)


if __name__ == "__main__":
    main()
