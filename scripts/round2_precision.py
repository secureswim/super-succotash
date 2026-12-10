"""Check Round 2 cached scores, initial ratios and sampled k3 contributions."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path.cwd()))
from training.data import load_groups, filter_policy_groups, dpo_batches
from training.engine import completion_logprobs
from training.losses import policy_gradient, dpo
from training.scores import load_cache, score_identity
from training.train import TinyPolicy, smoke_rows

CFG = "configs/bhaskera-qlora.yaml"
ADAPTER = "results/dpo-r1"


def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def measure(row, current, old, ref, kind):
    gap = torch.cat([a-b for a,b in zip(current, old, strict=True)]).abs()
    data = dict(task=row.get("task_id"), max_gap=gap.max().item(),
                mean_gap=gap.mean().item(), p95_gap=gap.quantile(.95).item())
    if kind == "pair":
        loss, stats = dpo(*(lp.sum() for lp in [*current, *ref]))
    else:
        behavior = [torch.tensor(v) for v in row["behavior_logprobs"]]
        loss, stats = policy_gradient(current, old, behavior, ref, torch.tensor(row["rewards"]).float())
        terms = []
        for i, (now, base) in enumerate(zip(current, ref, strict=True)):
            delta = base.double() - now.double()
            k3 = delta.expm1() - delta
            j = int(k3.argmax())
            terms.append((float(k3[j]) / len(now), i, j, float(k3.mean())))
        peak, i, j, _ = max(terms)
        total = sum(x[3] for x in terms)
        data.update(completion=i, position=j, token=row["token_ids"][i][j],
                    current_lp=current[i][j].item(), reference_lp=ref[i][j].item(),
                    behavior_lp=behavior[i][j].item(), peak_share=peak/total if total else 0.)
    return dict(data, loss=loss.item(), **stats)


def smoke():
    torch.manual_seed(42)
    model = TinyPolicy().eval()
    for kind, obj in [('pair','dpo'), ('group','corrected')]:
        for row in smoke_rows(obj):
            lp = completion_logprobs(model, row, 'cpu')
            stats = measure(row, lp, lp, lp, kind)
            assert stats['max_gap'] == 0 and stats.get('clip_fraction', 0) == 0
            emit(smoke=obj, **stats)


def select_batches(folder):
    fresh = load_groups('results/round1.jsonl')
    stale = load_groups('results/round0.jsonl')
    ident = score_identity(CFG, ADAPTER, 'base', base_model='models/llama-3.2-1b-instruct')
    pairs = list(dpo_batches(fresh,'results/pairs1.jsonl'))
    old, ref = load_cache(folder/'round2-pair-scores.json', pairs, 'cpu', ident)
    selected = [('pair', pairs[0], old[0], ref[0])]
    old, ref = load_cache(folder/'round2-group-scores.json', fresh+stale, 'cpu', ident)
    offset = 0
    for label, rows in [('fresh', fresh), ('stale', stale)]:
        items = []
        for row in rows:
            if len(set(row['rewards'])) > 1:
                info = measure(row, old[offset], old[offset], ref[offset], 'group')
                items.append((info, row, old[offset], ref[offset]))
            offset += 1
        worst = max(items, key=lambda x:x[0]['kl'])
        emit(source=label, mixed=len(items), median_kl=median(x[0]['kl'] for x in items),
             above_100=sum(x[0]['kl']>100 for x in items), first=items[0][0], worst=worst[0])
        selected.append((label, *items[0][1:]))
        if worst is not items[0]:
            selected.append((label+'-worst', *worst[1:]))
    return selected


def compare(mode, batches):
    from bhaskera.config import load_config
    from bhaskera.models import build_model
    from peft import set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    torch.manual_seed(42)
    cfg = load_config(CFG)
    if mode == 'bf16':
        cfg.model.dtype = 'bfloat16'
        cfg.model.quantization = 'none'
    device = torch.device('cuda')
    model, _ = build_model(cfg, device)
    loaded = set_peft_model_state_dict(model, load_peft_weights(ADAPTER, device=str(device)))
    if loaded.unexpected_keys or any('lora_' in x for x in loaded.missing_keys):
        raise ValueError('Round 1 adapter mismatch')
    model.eval()
    four_bit = any(type(m).__name__ == 'Linear4bit' for m in model.modules())
    if four_bit != (mode == 'nf4'):
        raise ValueError('Unexpected precision')
    emit(mode=mode, gpu=torch.cuda.get_device_name(), four_bit=four_bit,
         embedding=str(model.get_input_embeddings().weight.dtype))
    for label, row, old, ref in batches:
        current = [x.detach().cpu() for x in completion_logprobs(model, row, device)]
        with model.disable_adapter(), torch.no_grad():
            base = [x.cpu() for x in completion_logprobs(model, row, device)]
        ref_gap = max(float((a-b).abs().max()) for a,b in zip(base,ref,strict=True))
        emit(mode=mode, source=label, disabled_reference_gap=ref_gap,
             **measure(row, current, old, ref, label))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke','cache','bf16','nf4'])
    parser.add_argument('--folder', type=Path, default=Path('results'))
    args = parser.parse_args()
    if args.mode == 'smoke':
        with torch.no_grad():
            smoke()
    else:
        batches = select_batches(args.folder)
        if args.mode != 'cache':
            compare(args.mode, batches)
