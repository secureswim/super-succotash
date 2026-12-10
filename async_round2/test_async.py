"""CPU smoke test for publishing, consuming, and resuming asynchronous updates."""
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from async_round2 import actor, trainer
from async_round2.exchange import batch_manifests, digest, policies, policy_path
from training.train import TinyPolicy


class SmokePolicy(TinyPolicy):
    disable_adapter = staticmethod(nullcontext)

    def save_pretrained(self, directory):
        directory.mkdir()
        (directory / "adapter_config.json").write_text("{}")
        torch.save(self.state_dict(), directory / "adapter_model.safetensors")


def load_smoke_policy(config, adapter, device, *, scoring):
    model = SmokePolicy().to(device)
    model.load_state_dict(torch.load(adapter / "adapter_model.safetensors", weights_only=True))
    return model.eval()


def fixture_row(task, base_sha, adapter_sha):
    return dict(task_id=task, prompt_ids=[1, 2, 3], token_ids=[[i + 4, 3] for i in range(8)],
                behavior_logprobs=[[-2.8, -2.8]] * 8, completions=["SQL"] * 8, rewards=[1] + [0] * 7,
                sampler=dict(sha256=base_sha, adapter_sha256=adapter_sha, count=8,
                             temperature=1, top_k=0, top_p=1, min_p=0, repeat_penalty=1))


def write_rollouts(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class AsyncSmokeTest(unittest.TestCase):
    def test_actor_and_two_updates_with_retry(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            root = tmp / "exchange"
            base = tmp / "base.gguf"
            base.write_text("base")
            initial_gguf = tmp / "initial.gguf"
            initial_gguf.write_text("initial")
            initial_peft = tmp / "initial"
            SmokePolicy().save_pretrained(initial_peft)
            trainer.initialize(SimpleNamespace(exchange=root, adapter=initial_peft, gguf=initial_gguf,
                                               base_sha256=digest(base)))
            seed = tmp / "seed.jsonl"
            write_rollouts(seed, [fixture_row("seed", digest(base), None)])
            trainer.enqueue(SimpleNamespace(exchange=root, rollouts=[seed], version=-1, limit=None))

            actor_args = SimpleNamespace(
                exchange=root, lab="lab", worker=0, workers=1, tasks_per_shard=1, model=str(base),
                remote=None, max_shards=1, seed=42, sampler="sampler", threads=1, context=4096,
                anchors=None, few_shot=None, hf_tokenizer="tokenizer", mode="shared",
                max_tokens=384, quantization="Q4_K_M",
            )
            sqlkit = SimpleNamespace(load_tasks=lambda split: [{"task_id": "actor"}])

            def collect_fixture(args):
                self.assertEqual(args.count, 8)
                self.assertEqual(args.split, "train")
                write_rollouts(args.output, [fixture_row(args.task[0], digest(base), digest(args.adapter))])

            config = tmp / "train.yaml"
            config.write_text("{}")
            converter = tmp / "convert.py"
            converter.write_text(
                "from pathlib import Path\nimport hashlib, sys\n"
                "source = Path(sys.argv[-1]) / 'adapter_model.safetensors'\n"
                "Path(sys.argv[-2]).write_bytes(hashlib.sha256(source.read_bytes()).digest())\n"
            )
            args = SimpleNamespace(exchange=root, config=config, converter=converter, hf_base=tmp,
                                   max_groups=2, epochs=1, lr=2e-5, cap=2.0)
            cpu_update = partial(trainer.train_update, device_name="cpu")
            optimize = trainer.optimize

            def optimize_with_arrival(*args):
                steps = optimize(*args)
                yield next(steps)
                actor.run(actor_args)
                yield from steps

            with (patch.object(actor, "load_lab", return_value=(sqlkit, None)),
                  patch.object(actor, "collect", side_effect=collect_fixture),
                  patch.object(trainer, "load_model", side_effect=load_smoke_policy),
                  patch.object(trainer, "train_update", side_effect=cpu_update)):
                actor.run(actor_args)
                with patch.object(trainer, "optimize", side_effect=optimize_with_arrival):
                    trainer.update(args)
                self.assertEqual([r["lag"] for r in policies(root)[1]["batches"]], [1, 0])

                actor.run(actor_args)
                self.assertEqual(batch_manifests(root)["w0-000000002"]["version"], 1)
                broken_converter = tmp / "fail.py"
                broken_converter.write_text("raise SystemExit(3)\n")
                retry = SimpleNamespace(**{**vars(args), "converter": broken_converter})
                with self.assertRaises(trainer.subprocess.CalledProcessError):
                    trainer.update(retry)
                self.assertEqual(sorted(policies(root)), [0, 1])
                trainer.update(args)
                trainer.update(args)

            registry = policies(root)
            self.assertEqual(sorted(registry), [0, 1, 2])
            self.assertEqual([r["batch"] for r in registry[2]["batches"]],
                             ["w0-000000001", "w0-000000002"])
            adam = torch.load(policy_path(root, 2) / "optimizer.pt", weights_only=True)
            self.assertTrue(all(state["step"].item() == 4 for state in adam["state"].values()))
            summary = trainer.summarize_run(root, registry)
            self.assertEqual(summary["optimizer_steps"], 4)
            self.assertEqual(summary["updates"][2]["batches"][0]["overlapped_updates"], [1])
            self.assertEqual([group["lag"] for group in summary["updates"][2]["ess_by_lag"]], [0, 1])
            for group in summary["updates"][2]["ess_by_lag"]:
                self.assertTrue(0 < group["ess_fraction"] <= 1.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()
