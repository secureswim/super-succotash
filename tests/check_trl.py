"""C3 reference check on eight preference pairs scored by tiny CPU models."""
from types import SimpleNamespace

import torch
from trl import DPOTrainer

from training.engine import completion_logprobs
from training.losses import dpo
from training.train import TinyPolicy


def main():
    torch.manual_seed(27)
    policy = TinyPolicy().eval()
    reference = TinyPolicy().eval()
    fixtures = [dict(prompt_ids=[1, 2, i + 4], token_ids=[[i + 4, 3], [i + 5, 3]]) for i in range(8)]
    with torch.no_grad():
        scores = [
            torch.stack([torch.stack([v.sum() for v in completion_logprobs(model, row, "cpu")])
                         for row in fixtures]).T
            for model in (policy, reference)
        ]
    args = [*scores[0], *scores[1]]
    config = SimpleNamespace(accelerator=SimpleNamespace(device=torch.device("cpu")), beta=0.1,
                             reference_free=False, f_divergence_type="reverse_kl",
                             label_smoothing=0.0, loss_type="sigmoid")
    expected = DPOTrainer.dpo_loss(config, *args)[0]
    for index in range(8):
        actual, _ = dpo(*(values[index:index + 1] for values in args))
        torch.testing.assert_close(actual, expected[index], atol=1e-4, rtol=0)
    print("C3: matched TRL on all eight CPU fixture pairs")


if __name__ == "__main__":
    main()
