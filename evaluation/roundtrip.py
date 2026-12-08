"""C5 comparison of a merged HF policy and its GGUF adapter on the same prompts."""
import argparse
import json
import math

import torch
from transformers import StoppingCriteria

from environment.campus import CHAT_TEMPLATE_DATE, load_lab
from sampler.rollouts import worker
from training.engine import completion_logprobs


class StopOnGreedyMismatch(StoppingCriteria):
    """End generation once the two token sequences cannot match exactly."""

    def __init__(self, prompt_length, expected):
        self.prompt_length = prompt_length
        self.expected = expected

    def __call__(self, input_ids, scores, **kwargs):
        index = input_ids.shape[1] - self.prompt_length - 1
        if index >= len(self.expected):
            return torch.ones(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        return input_ids[:, -1] != self.expected[index]


def compare(model, tokenizer, request, sqlkit, tasks, limit):
    matches = 0
    hf_nll, gguf_nll, count = 0.0, 0.0, 0
    for task in tasks:
        messages = sqlkit.render_prompt(task)
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               date_string=CHAT_TEMPLATE_DATE)
        result = request(dict(prompt_ids=prompt, mode="naive", seed=0, max_tokens=limit,
                              count=1, greedy=True))
        gguf_ids = result["answers"][0]["ids"]
        tokens = torch.tensor([prompt])
        hf_ids = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                do_sample=False, max_new_tokens=limit,
                                stopping_criteria=[StopOnGreedyMismatch(len(prompt), gguf_ids)],
                                pad_token_id=tokenizer.eos_token_id)[0, len(prompt):].tolist()
        matches += hf_ids == gguf_ids

        # Both score the exact same fixed, verifier-backed SQL continuation.
        completion = tokenizer.encode(f"```sql\n{task['gold_sql']}\n```", add_special_tokens=False)
        row = dict(prompt_ids=prompt, token_ids=[completion])
        hf_nll -= completion_logprobs(model, row, "cpu")[0].sum().item()
        gguf_nll -= sum(request(dict(prompt_ids=prompt, ids=completion))["logprobs"])
        count += len(completion)
    return dict(prompts=len(tasks), greedy_exact_matches=matches, agreement=matches / len(tasks),
                fixed_target_tokens=count, hf_perplexity=math.exp(hf_nll / count),
                gguf_perplexity=math.exp(gguf_nll / count))


def main():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("hf", "peft", "sampler", "model", "adapter"):
        p.add_argument(f"--{arg}", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--lab", default="lab")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.hf, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=torch.float32, local_files_only=True)
    model = PeftModel.from_pretrained(base, args.peft).merge_and_unload().eval()
    sqlkit, _ = load_lab(args.lab)
    tasks = sqlkit.load_tasks("train")[:20]
    with torch.inference_mode(), worker(args) as request:
        print(json.dumps(compare(model, tokenizer, request, sqlkit, tasks, args.max_tokens), indent=2))


if __name__ == "__main__":
    main()
