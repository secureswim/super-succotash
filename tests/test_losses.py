import math
import unittest

import torch

from training.losses import advantages, dpo, policy_gradient


class LossChecks(unittest.TestCase):
    def test_c2_bandit(self):
        torch.manual_seed(42)
        behavior = torch.tensor([0.16, 0.18, 0.20, 0.22, 0.24])
        reference = torch.full((5,), -math.log(5))
        pg = torch.zeros(5, requires_grad=True)
        preference = torch.zeros(5, requires_grad=True)
        optim = torch.optim.Adam([pg, preference], lr=0.07)
        for _ in range(240):
            actions = behavior.multinomial(8, replacement=True)
            rewards = (actions == 4).float()
            current = pg.log_softmax(0)[actions]
            loss, _ = policy_gradient(list(current[:, None]), list(current.detach()[:, None]),
                                      list(behavior.log()[actions, None]),
                                      list(reference[actions, None]), rewards)
            chosen, rejected = actions.max(), actions.min()
            values = preference.log_softmax(0)
            pair_loss, _ = dpo(values[chosen], values[rejected], reference[chosen], reference[rejected])
            optim.zero_grad()
            (loss + pair_loss).backward()
            optim.step()
        self.assertEqual(pg.argmax().item(), 4)
        self.assertEqual(preference.argmax().item(), 4)
        self.assertGreater(pg.softmax(0)[4].item(), 0.75)

    def test_c3_identity(self):
        chosen = torch.tensor([-1., -2.])
        rejected = torch.tensor([-2., -3.])
        loss, _ = dpo(chosen, rejected, chosen, rejected)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)

    def test_c4_reinforce_limit(self):
        logits = torch.tensor([[0.3, 0.7], [0.2, 0.8]], requires_grad=True)
        current = logits.log_softmax(-1).diagonal()[:, None]
        cached = list(current.detach())
        rewards = torch.tensor([0., 1.])
        loss, _ = policy_gradient(list(current), cached, cached, cached, rewards)
        expected = -(current.squeeze(-1) * advantages(rewards)).mean()
        g1 = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        g2 = torch.autograd.grad(expected, logits)[0]
        torch.testing.assert_close(g1, g2)


if __name__ == "__main__":
    unittest.main()
