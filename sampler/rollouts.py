"""Collect scored rollouts or independently rescore saved completions (C1)."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import time
from threading import Event, Thread

import psutil

from environment.campus import CHAT_TEMPLATE_DATE, load_lab
from environment.pruning import prune_schema


@contextmanager
def worker(args):
    command = [args.sampler, args.model, str(args.threads), str(args.context)]
    if args.adapter:
        command.append(args.adapter)
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
    )
    stop = Event()
    rss = [0]

    def monitor():
        child = psutil.Process(process.pid)
        while not stop.is_set():
            try:
                memory = child.memory_info()
                rss[0] = max(rss[0], getattr(memory, "peak_wset", memory.rss))
            except psutil.NoSuchProcess:
                return
            stop.wait(0.05)

    monitor_thread = Thread(target=monitor, daemon=True)
    monitor_thread.start()
    try:
        def request(value):
            process.stdin.write(json.dumps(value) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("llama.cpp worker exited without a result")
            result = json.loads(line)
            result["peak_rss_bytes"] = rss[0]
            return result
        yield request
    finally:
        stop.set()
        monitor_thread.join()
        process.stdin.close()
        process.stdout.close()
        process.wait()


def checksum(path):
    if not path:
        return None
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(args):
    sqlkit, verifier = load_lab(args.lab)
    tasks = sqlkit.load_tasks(args.split)
    if args.task:
        tasks = [task for task in tasks if task["task_id"] in args.task]
    if args.limit:
        tasks = tasks[:args.limit]
    if not tasks:
        raise ValueError("no tasks selected")
    seed_base = args.seed
    if seed_base is None:
        seed_base = 42 + 100_000 * args.round
        if args.split == "heldout":
            seed_base += 1_000_000
    anchors = json.loads(Path(args.anchors).read_text(encoding="utf-8")) if args.anchors else None
    few_shot = None
    few_shot_sha = None
    if args.few_shot:
        block = Path(args.few_shot).read_bytes()
        few_shot = block.decode("utf-8").strip()
        if not few_shot:
            raise ValueError("few-shot prefix is empty")
        few_shot_sha = hashlib.sha256(block).hexdigest()
    model_sha = checksum(args.model)
    adapter_sha = checksum(args.adapter)
    tokenizer = None
    if args.hf_tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.hf_tokenizer, local_files_only=True)
    output = Path(args.output)
    partial = output.with_suffix(output.suffix + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    with worker(args) as request, partial.open("w", encoding="utf-8") as f:
        for index, task in enumerate(tasks):
            messages = sqlkit.render_prompt(task)
            if anchors:
                schema = sqlkit.schema_text()
                pruned = prune_schema(schema, task["question"], anchors)
                messages[1]["content"] = messages[1]["content"].replace(schema, pruned, 1)
            if few_shot is not None:
                question = f"\n\nQuestion: {task['question']}"
                content = messages[1]["content"]
                if not content.endswith(question):
                    raise ValueError("few-shot prefix expects the campus SQL prompt layout")
                messages[1]["content"] = content.removesuffix(question) + f"\n\n{few_shot}" + question
            seed = seed_base + index
            config = dict(messages=messages, mode=args.mode, seed=seed,
                          max_tokens=args.max_tokens, count=args.count)
            if tokenizer is not None:
                config["prompt_ids"] = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, date_string=args.date_string)
                config["prompt_text"] = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, date_string=args.date_string)
            result = request(config)
            start = time.perf_counter()
            answers = result.pop("answers")
            texts = [a["text"] for a in answers]
            rewards = [verifier.reward(answer, task)[0] for answer in texts]
            result["score_s"] = time.perf_counter() - start
            row = dict(task_id=task["task_id"], model=Path(args.model).name, temperature=1.0,
                       max_tokens=args.max_tokens, completions=texts, rewards=rewards,
                       token_ids=[a["ids"] for a in answers],
                       behavior_logprobs=[a["logprobs"] for a in answers], messages=messages,
                       sampler=dict(model=Path(args.model).name, sha256=model_sha, adapter_sha256=adapter_sha, quantization=args.quantization,
                                    temperature=1, top_k=0, top_p=1, min_p=0, repeat_penalty=1,
                                    round=args.round, seed=seed, mode=args.mode, count=args.count,
                                    threads=args.threads, context=args.context, pruning=bool(anchors),
                                    prompt_source="hf" if tokenizer is not None else "gguf"),
                       **result)
            if few_shot_sha is not None:
                row["sampler"]["few_shot_sha256"] = few_shot_sha
            if tokenizer is not None:
                row["sampler"]["date_string"] = args.date_string
            f.write(json.dumps(row) + "\n")
            f.flush()
    partial.replace(output)
    print(f"{len(tasks)} tasks written to {output}")


def check(args):
    model_sha = checksum(args.model)
    adapter_sha = checksum(args.adapter)
    worst = 0.0
    count = 0
    with open(args.rollouts, encoding="utf-8") as f, worker(args) as request:
        for line in f:
            row = json.loads(line)
            settings = row["sampler"]
            if (settings["sha256"], settings.get("adapter_sha256"), settings["context"], settings["threads"]) != (
                    model_sha, adapter_sha, args.context, args.threads):
                raise ValueError("rescore requires the original model, context and thread count")
            # Replay in the original batch and task order. CPU kernels can produce
            # different logits for single-stream and batched shapes.
            config = dict(messages=row["messages"], forced_ids=row["token_ids"],
                          mode=settings["mode"], seed=settings["seed"],
                          count=settings["count"], max_tokens=row["max_tokens"])
            if settings.get("prompt_source") == "hf":
                config["prompt_ids"] = row["prompt_ids"]
            replay = request(config)
            if replay["prompt_ids"] != row["prompt_ids"]:
                raise ValueError("prompt tokenization changed before rescoring")
            for answer, logged in zip(replay["answers"], row["behavior_logprobs"], strict=True):
                actual = answer["logprobs"]
                worst = max(worst, *(abs(a - b) for a, b in zip(actual, logged, strict=True)))
                count += 1
                if count == args.check_count:
                    break
            if count == args.check_count:
                break
    print(f"C1: {count} completions, max log-probability error {worst:.8g}")
    if count != args.check_count or worst > 1e-3:
        raise SystemExit("C1 failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sampler", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", help="converted GGUF LoRA adapter")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--context", type=int, default=4096)
    subs = p.add_subparsers(dest="command", required=True)
    run = subs.add_parser("collect")
    run.add_argument("--lab", default="lab")
    run.add_argument("--output", required=True)
    run.add_argument("--mode", choices=["shared", "naive"], default="shared")
    run.add_argument("--task", action="append")
    run.add_argument("--split", choices=["train", "heldout"], default="train")
    run.add_argument("--round", type=int, default=0)
    run.add_argument("--count", type=int, default=8, choices=range(1, 9))
    run.add_argument("--max-tokens", type=int, default=384, choices=range(1, 385), metavar="1..384")
    run.add_argument("--quantization", default="Q4_K_M")
    run.add_argument("--seed", type=int, help="override the seed base for this split and round")
    run.add_argument("--limit", type=int)
    run.add_argument("--anchors")
    run.add_argument("--few-shot", help="text examples inserted before each campus SQL question")
    run.add_argument("--hf-tokenizer", help="local HF snapshot for exact chat-template tokens")
    run.add_argument("--date-string", default=CHAT_TEMPLATE_DATE, help="HF chat-template render date")
    c1 = subs.add_parser("check")
    c1.add_argument("rollouts")
    c1.add_argument("--check-count", type=int, default=20)
    args = p.parse_args()
    (collect if args.command == "collect" else check)(args)


if __name__ == "__main__":
    main()
