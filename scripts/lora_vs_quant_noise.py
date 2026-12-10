"""Compare each LoRA update with the Q4_K_M rounding error on the same weight.

If ||B A * alpha/r|| is small next to ||W - dequant(Q4(W))||, the quantized base
moves the policy more than the adapter does, and greedy outputs on Q4_K_M cannot
track the merged HF model closely, whatever the adapter conversion does.
"""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from safetensors.torch import load_file

GGUF_NAMES = dict(q_proj="attn_q", k_proj="attn_k", v_proj="attn_v", o_proj="attn_output",
                  gate_proj="ffn_gate", up_proj="ffn_up", down_proj="ffn_down")


def permute(weights, heads):
    """Row order llama.cpp's converter uses for Llama Q and K projections."""
    return (weights.reshape(heads, 2, weights.shape[0] // heads // 2, *weights.shape[1:])
            .swapaxes(1, 2).reshape(weights.shape))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, required=True, help="HF snapshot used to build the GGUF")
    p.add_argument("--gguf", type=Path, required=True, help="Q4_K_M base GGUF")
    p.add_argument("--peft", type=Path, required=True, help="PEFT adapter directory")
    args = p.parse_args()

    config = json.loads((args.hf / "config.json").read_text())
    heads = dict(q_proj=config["num_attention_heads"], k_proj=config["num_key_value_heads"])
    lora_config = json.loads((args.peft / "adapter_config.json").read_text())
    scale = lora_config["lora_alpha"] / lora_config["r"]
    base = {}
    for shard in sorted(args.hf.glob("*.safetensors")):
        base.update(load_file(shard))
    adapter = load_file(args.peft / "adapter_model.safetensors")
    quantized = {t.name: t for t in GGUFReader(args.gguf).tensors}

    ratios = {name: [] for name in GGUF_NAMES}
    for key, a in adapter.items():
        if ".lora_A." not in key:
            continue
        b = adapter[key.replace(".lora_A.", ".lora_B.")]
        module = key.split(".lora_A.")[0].split("model.layers.", 1)[1]  # e.g. 3.self_attn.q_proj
        layer, _, proj = module.split(".")
        weight = base[f"model.layers.{module}.weight"].float().numpy()
        tensor = quantized[f"blk.{layer}.{GGUF_NAMES[proj]}.weight"]
        restored = dequantize(tensor.data, tensor.tensor_type).reshape(weight.shape)
        if proj in heads:
            weight = permute(weight, heads[proj])  # match the GGUF row order
        delta = (b.float() @ a.float()).numpy() * scale
        ratios[proj].append(float(np.linalg.norm(delta) / np.linalg.norm(weight - restored)))

    print(f"LoRA scale alpha/r = {scale}")
    print(f"{'module':<10}{'layers':>7}{'median':>10}{'min':>10}{'max':>10}   ||dW_lora|| / ||W - Q4(W)||")
    for proj, values in ratios.items():
        if values:
            print(f"{proj:<10}{len(values):>7}{median(values):>10.3f}{min(values):>10.3f}{max(values):>10.3f}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
