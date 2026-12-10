"""Write the CPU FP32 PEFT merge in layer shards, within the C5 memory limit."""
import json
from pathlib import Path
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def main():
    source, adapter, output = map(Path, sys.argv[1:])
    torch.set_num_threads(3)
    config = json.loads((adapter / "adapter_config.json").read_text())
    if (config["peft_type"] != "LORA" or config["bias"] != "none"
            or any(config.get(flag) for flag in (
                "fan_in_fan_out", "use_dora", "use_rslora", "lora_bias", "alpha_pattern",
                "rank_pattern", "modules_to_save", "use_qalora"))):
        raise ValueError("Expected standard, unscaled-rank LoRA with uniform alpha/r")
    scale = config["lora_alpha"] / config["r"]
    weights = load_file(adapter / "adapter_model.safetensors")
    targets = {key.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight"): key
               for key in weights if key.endswith(".lora_A.weight")}
    if len(targets) != 112 or len(weights) != 224:
        raise ValueError("Expected 112 LoRA A/B pairs")
    output.mkdir()
    for name in ("config.json", "generation_config.json"):
        shutil.copyfile(source / name, output / name)
    index = {}
    size = 0
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as base:
        keys = list(base.keys())
        if not targets.keys() <= set(keys):
            raise ValueError("Adapter targets missing in snapshot")
        for number, key in enumerate(keys, 1):
            weight = base.get_tensor(key).to(dtype=torch.float32, copy=True)
            if key in targets:
                a_key = targets[key]
                a = weights[a_key].float()
                b = weights[a_key.replace(".lora_A.", ".lora_B.")].float()
                weight.add_((b @ a) * scale)
            shard = f"model-{number:05d}-of-{len(keys):05d}.safetensors"
            save_file({key: weight}, output / shard, metadata={"format": "pt"})
            index[key] = shard
            size += weight.numel() * weight.element_size()
    (output / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": size}, "weight_map": index}), encoding="utf-8")
    print(f"Saved {len(index)} tensors, including {len(targets)} merged weights, to {output}")


if __name__ == "__main__":
    main()
