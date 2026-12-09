import tempfile
from contextlib import nullcontext
from pathlib import Path
import unittest

import torch

from evaluation.off_policy import summarize
from evaluation.pass_at_k import evaluate, pass_at_k
from training.scores import key, load_cache, write_cache
from training.train import TinyPolicy, smoke_rows


class PipelineChecks(unittest.TestCase):
    def test_score_cache_requires_the_exact_batch_shape(self):
        model = TinyPolicy()
        rows = smoke_rows("corrected")
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "scores.json"
            write_cache(model, rows, torch.device("cpu"), nullcontext, True, "test", target)
            pair = dict(rows[0], token_ids=rows[0]["token_ids"][:2])
            with self.assertRaises(ValueError):
                load_cache(target, [pair], torch.device("cpu"), "test")
            write_cache(model, [pair], torch.device("cpu"), nullcontext, True, "test", target)
            old, reference = load_cache(target, [pair], torch.device("cpu"), "test")
            self.assertEqual(len(old[0]), 2)
            torch.testing.assert_close(old[0][0], reference[0][0])
            with self.assertRaises(ValueError):
                load_cache(target, [pair], torch.device("cpu"), "different")

    def test_off_policy_summary_reports_uniform_sequence_weights(self):
        row = dict(prompt_ids=[1], token_ids=[[2, 3], [4, 5]],
                   behavior_logprobs=[[-2., -2.], [-2., -2.]])
        scores = {key([1], ids): [[-2., -2.], [-2., -2.]] for ids in row["token_ids"]}
        diagnostics = summarize([row], scores, cap=2)
        self.assertEqual(diagnostics["truncated_fraction"], 0)
        self.assertEqual(diagnostics["sequence_ess"], 2)

    def test_pass_at_k_combines_independent_waves(self):
        first = dict(task_id="T", rewards=[1] + [0] * 7, sampler=dict(sha256="model", seed=1))
        second = dict(task_id="T", rewards=[0] * 8, sampler=dict(sha256="model", seed=2))
        self.assertEqual(evaluate([[first], [second]], ["T"]), {"pass@1": 1 / 16, "pass@8": 0.5})
        self.assertEqual(pass_at_k(16, 0, 8), 0)
        with self.assertRaises(ValueError):
            evaluate([[first], [first]], ["T"])
        with self.assertRaises(ValueError):
            evaluate([[first | {"rewards": [1] * 7}], [second | {"rewards": [0] * 9}]], ["T"])
        with self.assertRaises(ValueError):
            evaluate([[first], [second | {"rewards": [0.5] + [0] * 7}]], ["T"])


if __name__ == "__main__":
    unittest.main()
