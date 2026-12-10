import unittest

import torch

from training.engine import completion_logprobs
from kto.train import TinyPolicy, batch_completion_logprobs, kto, kto_batches


class KTOChecks(unittest.TestCase):
    def test_kto_label_signs_and_detached_kl(self):
        current = torch.zeros(2, requires_grad=True)
        reference = torch.zeros(2, requires_grad=True)
        shifted_current = torch.tensor([1., 3.], requires_grad=True)
        shifted_reference = torch.tensor([0., 2.], requires_grad=True)
        labels = torch.tensor([True, False])
        loss, metrics = kto(current, reference, shifted_current, shifted_reference, labels,
                            beta=1., desirable_weight=2.)
        expected = (2 * torch.sigmoid(torch.tensor(1.)) + torch.sigmoid(torch.tensor(-1.))) / 2
        torch.testing.assert_close(loss, expected)
        self.assertEqual(metrics["kl"], 1.)
        loss.backward()
        self.assertLess(current.grad[0].item(), 0.)
        self.assertGreater(current.grad[1].item(), 0.)
        for fixed in (reference, shifted_current, shifted_reference):
            self.assertIsNone(fixed.grad)

    def test_kto_shifts_to_another_prompt_even_for_last_singleton(self):
        groups = [dict(prompt_ids=[1], token_ids=[[3], [4]], rewards=[0, 0]),
                  dict(prompt_ids=[1, 2], token_ids=[[5]], rewards=[1])]
        batches = list(kto_batches(groups, batch_size=2))
        self.assertEqual([len(batch.labels) for batch in batches], [2, 1])
        self.assertEqual(sum(sum(batch.labels) for batch in batches), 1)
        prompt_for = {tuple(ids): group["prompt_ids"] for group in groups for ids in group["token_ids"]}
        for batch in batches:
            for prompt, ids in zip(batch.prompts, batch.shifted_completions, strict=True):
                self.assertNotEqual(prompt, prompt_for[tuple(ids)])

    def test_mixed_length_batch_scores_completion_tokens_only(self):
        model = TinyPolicy()
        device = torch.device("cpu")
        prompts, answers = ([1, 2], [3, 4, 5, 6]), ([7, 8, 9], [10, 11])
        scores = batch_completion_logprobs(model, prompts, answers, device)
        for prompt, answer, actual in zip(prompts, answers, scores, strict=True):
            expected, = completion_logprobs(model, dict(prompt_ids=prompt, token_ids=[answer]), device)
            self.assertEqual(actual.shape, (len(answer),))
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
