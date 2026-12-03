"""Compare the rollout's actual token prefix with the HF tokenizer."""
import argparse
import json

from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", required=True)
    p.add_argument("--rollouts", required=True)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.hf)
    count = 0
    with open(args.rollouts, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            expected = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
            if expected != row["prompt_ids"]:
                raise ValueError(f"prompt token mismatch on {row['task_id']}")
            count += 1
    if not count:
        raise ValueError("no rollouts")
    print(f"{count} prompts match exactly")


if __name__ == "__main__":
    main()
