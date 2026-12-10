# KTO bonus

Use the original Round-0 rollout file that produced the archived DPO pairs.
Keep the extracted handoff in `kto/handoff/`. Git ignores that directory and
the local models, rollouts, and results. Run the commands from the repo root.

```sh
python3 -m kto.train --smoke --rollouts kto/handoff/results/round0.jsonl
python3 -m unittest kto.test_kto
```

The smoke test uses a tiny policy with a compact vocabulary and preserves the
saved token boundaries. Each step prints the loss and gradient norm.

On Param Rudra, set `ROLLOUTS` to the cluster copy of `results/round0.jsonl`
and `QLORA_CONFIG` to the original DPO QLoRA config. After the smoke test passes,
submit one KTO job with the account and reservation for your allocation.

```sh
sbatch kto/train.sbatch --config "$QLORA_CONFIG" \
  --rollouts "$ROLLOUTS" --output kto/results/kto-r1 --epochs 2 \
  --batch-size 4 --beta 0.1 --desirable-weight 1 --undesirable-weight 1
```

The job scores the saved and shifted completions with the frozen unquantized
BF16 base, then trains a fresh NF4 QLoRA adapter. Two epochs are two passes over
the same data in that job.

Record the job in `gpu_budget.csv`. Convert the adapter to GGUF and evaluate on
the same held-out tasks, prompt rendering, sampling settings, and two seeds as
original DPO. Report pass@1, pass@8, label counts, class weights, and allocated GPU minutes.
