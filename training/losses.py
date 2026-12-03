"""Objectives from final-project.pdf, Part B."""
import math

import torch
from torch.nn import functional as F


def dpo(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """Inputs are completion log-probability sums, one per preference pair."""
    margin = beta * ((chosen - ref_chosen.detach()) - (rejected - ref_rejected.detach()))
    return -F.logsigmoid(margin).mean(), {
        "margin": margin.detach().mean().item(),
        "accuracy": (margin.detach() > 0).float().mean().item(),
    }


def advantages(rewards):
    """Normalize rewards over completions of the same task."""
    return (rewards - rewards.mean()) / (rewards.std(correction=0) + 1e-6)


def policy_gradient(current, old, behavior, reference, rewards, *,
                    clip=0.2, cap=2.0, beta=0.02, naive=False):
    """Each list contains one [completion_tokens] tensor per completion of one task."""
    adv = advantages(rewards)
    objectives, clips, weights, kls = [], [], [], []
    for now, prev, sampled, ref, a in zip(current, old, behavior, reference, adv, strict=True):
        now = now.float()
        log_ratio = now - (sampled if naive else prev).detach()
        ratio = log_ratio.exp()
        bounded = ratio.clamp(1 - clip, 1 + clip)
        weight = (prev.detach() - sampled.detach()).clamp(max=math.log(cap)).exp()
        if naive:
            weight = torch.ones_like(ratio)
        delta = ref.detach() - now
        kl = delta.expm1() - delta
        surrogate = torch.minimum(ratio * a, bounded * a)
        objectives.append((-weight * surrogate + beta * kl).sum())
        clips.append((bounded != ratio).float().mean())
        weights.append(weight.mean())
        kls.append(kl.mean())
    return torch.stack(objectives).sum() / sum(item.numel() for item in current), {
        name: torch.stack(values).detach().mean().item()
        for name, values in (("clip_fraction", clips), ("mean_weight", weights), ("kl", kls))
    }
