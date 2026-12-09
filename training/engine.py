"""Teacher-forced training on previously sampled completion tokens."""
import warnings

import torch

from training.losses import dpo, policy_gradient


def completion_logprobs(model, row, device):
    """Return ragged vectors. Logit at position t-1 predicts the token at t."""
    prompt = row["prompt_ids"]
    answers = row["token_ids"]
    width = len(prompt) + max(map(len, answers))
    tokens = torch.zeros((len(answers), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for index, answer in enumerate(answers):
        ids = prompt + answer
        tokens[index, :len(ids)] = torch.tensor(ids, device=device)
        mask[index, :len(ids)] = 1
    logits = model(input_ids=tokens, attention_mask=mask, use_cache=False).logits
    begin = len(prompt) - 1
    shifted = logits[:, begin:-1].float()
    selected = shifted.gather(-1, tokens[:, begin + 1:].unsqueeze(-1)).squeeze(-1)
    logprobs = selected - shifted.logsumexp(-1)
    return [logprobs[i, :len(answer)] for i, answer in enumerate(answers)]


def prepass(model, rows, device, reference_context, same_reference=False):
    """Cache fixed round-start and adapter-disabled reference probabilities."""
    with torch.no_grad():
        old = [completion_logprobs(model, row, device) for row in rows]
        if same_reference:
            return old, old
        with reference_context():
            reference = [completion_logprobs(model, row, device) for row in rows]
    return old, reference


def train(model, rows, objective, device, reference_context, *, epochs, lr, cap, scores=None,
          same_reference=False, check_initial_policy=False, max_steps=None):
    if not rows:
        raise ValueError("no usable training batches")
    model.eval()  # Deterministic probability ratios during both passes.
    old, reference = scores if scores is not None else prepass(
        model, rows, device, reference_context, same_reference)
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for epoch in range(epochs):
        for step, (row, previous, ref) in enumerate(zip(rows, old, reference, strict=True)):
            if max_steps is not None and epoch * len(rows) + step >= max_steps:
                return
            current = completion_logprobs(model, row, device)
            if objective == "dpo":
                loss, metrics = dpo(*(lp.sum() for lp in [*current, *ref]))
            else:
                behavior = [torch.tensor(lp, device=device) for lp in row["behavior_logprobs"]]
                rewards = torch.tensor(row["rewards"], device=device)
                loss, metrics = policy_gradient(current, previous, behavior, ref, rewards,
                                                naive=objective == "naive", cap=cap)
            if check_initial_policy and epoch == 0 and step == 0:
                gap = max((now.detach() - cached).abs().max().item()
                          for now, cached in zip(current, previous, strict=True))
                metrics["max_initial_logprob_gap"] = gap
                if gap > 1e-3:
                    warnings.warn(f"Initial policy differs from cached pi_old by up to {gap:.6g} log-probability",
                                  stacklevel=2)
            optim.zero_grad()
            loss.backward()
            optim.step()
            yield dict(epoch=epoch, step=step, loss=loss.item(), **metrics)
