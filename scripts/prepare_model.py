"""Convert an authorized local HF checkpoint into Q4_K_M for round 0."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--llama-source", type=Path, required=True)
    p.add_argument("--quantizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    intermediate = args.output.with_suffix(".f16.gguf")
    subprocess.run([sys.executable, str(args.llama_source / "convert_hf_to_gguf.py"), str(args.hf),
                    "--outfile", str(intermediate), "--outtype", "f16"], check=True)
    subprocess.run([str(args.quantizer.resolve()), str(intermediate), str(args.output), "Q4_K_M"], check=True)
    with args.output.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    args.output.with_suffix(".json").write_text(json.dumps({
        "hf": str(args.hf.resolve()), "sha256": digest, "quantization": "Q4_K_M"
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
