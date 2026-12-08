"""Compare the rollout's actual token prefix with the HF tokenizer."""
import argparse
import json
import re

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
            date = row.get("sampler", {}).get("date_string")
            if date is None:
                # Older HF rollouts saved the rendered date in prompt_text.
                match = re.search(r"^Today Date: ([^\r\n]+)", row.get("prompt_text", ""), re.MULTILINE)
                date = match.group(1) if match else "26 Jul 2024"
            expected = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True,
                                                     date_string=date)
            if expected != row["prompt_ids"]:
                raise ValueError(f"prompt token mismatch on {row['task_id']}")
            count += 1
    if not count:
        raise ValueError("no rollouts")
    print(f"{count} prompts match exactly")


if __name__ == "__main__":
    main()
