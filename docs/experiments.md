# Training and evaluation

Use the pinned checkpoint, matched GGUF, and validated round-0 data from
[pre-GPU setup](pre-gpu.md). The shell commands run from the repository root.
Set the cluster account and reservation to your current allocation.

## Round 1 submission runs

Run the following from the repo root in Bash after loading the course GPU
environment and setting `ACCOUNT` and `RESERVATION` for your allocation. These
commands use the current trainer. The original B2 trio used 424 updates per
policy including uniform-reward groups. The current corrected B2 trainer
filters zero-variance groups. Use the archived checkpoints and hashes to
reproduce the reported evaluation.

```bash
cfg=configs/bhaskera-qlora.yaml
submit=(sbatch --parsable --account="${ACCOUNT:?set ACCOUNT}" --reservation="${RESERVATION:?set RESERVATION}")
score_job=$("${submit[@]}" slurm/train.sbatch --config "$cfg" \
  --rollouts results/round0.jsonl --prepass-output results/scores0.json)
for objective in dpo corrected naive; do
  extra=()
  if [[ "$objective" == dpo ]]; then
    extra+=(--pairs results/pairs0.jsonl)
  fi
  "${submit[@]}" --dependency="afterok:${score_job%%;*}" slurm/train.sbatch \
    --config "$cfg" --objective "$objective" --rollouts results/round0.jsonl \
    --score-cache results/scores0.json --output "results/${objective}-r1" "${extra[@]}"
done
```

## Supplemental BF16 Round 1

Regenerate the unquantized BF16 teacher-forced cache after switching from NF4
to BF16 LoRA. The cache fingerprint includes the YAML bytes. Train each
objective from that same BF16 base with the new cache. Use new output paths to
preserve the original cache and adapters. At step zero, check the logged
`max_initial_logprob_gap`, the DPO margin and loss, and corrected B2 clipping.
Naive B2 clips against the CPU behavior policy and can clip at step zero.

```sh
sbatch slurm/train.sbatch --config configs/bhaskera.yaml \
  --rollouts results/round0.jsonl --prepass-output results/scores0-bf16-lora.json
sbatch slurm/train.sbatch --objective dpo --config configs/bhaskera.yaml \
  --rollouts results/round0.jsonl --pairs results/pairs0.jsonl \
  --score-cache results/scores0-bf16-lora.json --output results/dpo-r1-bf16
for objective in corrected naive; do
  sbatch slurm/train.sbatch --objective "$objective" --config configs/bhaskera.yaml \
    --rollouts results/round0.jsonl --score-cache results/scores0-bf16-lora.json \
    --output "results/${objective}-r1-bf16"
done
```

## Adapter conversion and C5

Copy the trained PEFT adapter to the CPU machine. Convert it using the pinned
llama.cpp checkout and the exact base snapshot used for the GGUF.

```sh
python /path/to/llama.cpp/convert_lora_to_gguf.py --base /path/to/snapshot \
  --outfile models/dpo-r1.gguf results/dpo-r1
python -m evaluation.roundtrip --hf /path/to/snapshot --peft results/dpo-r1 \
  --sampler build/ldls_sampler --model models/round0-q4_k_m.gguf --adapter models/dpo-r1.gguf
```

C5 compares greedy token sequences across 20 training prompts and teacher-forces
the same fixed gold SQL continuations in both engines for perplexity.

## Round 2

Select the round-1 starting policy using training-side validation. Produce
fresh rollouts from its adapter by supplying `--adapter` to the sampler and
`--round 1` to `collect`. With no `--seed` override, training seed bases are
`42` for Round 0 and `100042` for Round 1. The sampler records each task's
actual seed. Mine DPO pairs from the fresh rollouts. Generate one
prepass for fresh and stale groups together by passing both paths to
`--rollouts` and the chosen PEFT adapter to `--initial-adapter`.

Train iterative DPO with the fresh rollout and pair files, and corrected B2
with both rollout files. Keep the same `--initial-adapter` and `--reference`
settings in prepass and training. The default `--reference base` anchors the
new round to the original base. Use `--reference initial` to compare the
round-start policy as the reference. Vary `--cap` for a clipping ablation.

Run `python -m evaluation.off_policy --rollouts results/round0.jsonl --score-cache
results/scores0.json --token-csv results/round0-gap.csv` to generate the token
log-ratio histogram inputs and truncation fraction. Supply the round-2 score
cache for sequence-level stale-data ESS under the round-1 policy.

## Held-out evaluation

For each of the six policies, collect the held-out split twice, eight samples
per task in each wave. Set `--seed 1000042` and `--seed 1010042` for the two
waves to keep their seed ranges distinct from training. Use the same
prompt, quantization, and sampling settings across all six models, with
`--adapter` set to the relevant GGUF adapter for trained policies. Pass the
matching HF snapshot with `--hf-tokenizer` in every collection.
The archived 1B evaluation used the unpruned HF chat template with
`--date-string "26 Jul 2024"`, 3 threads, a 4,096-token context, a 384-token
generation limit and shared sampling. Here is the base arm. For a trained
policy, add its `--adapter` before `collect` and use unique output paths.

```bash
for seed in 1000042 1010042; do
  python -m sampler.rollouts --sampler ./build/ldls_sampler \
    --model models/round0-q4_k_m.gguf --threads 3 --context 4096 collect \
    --split heldout --seed "$seed" --count 8 --max-tokens 384 \
    --hf-tokenizer /path/to/snapshot --date-string "26 Jul 2024" \
    --output "results/base-eval-${seed}.jsonl"
done
python -m evaluation.pass_at_k results/base-eval-1000042.jsonl results/base-eval-1010042.jsonl
```

The evaluator checks that both waves cover all held-out tasks, have distinct
per-task seeds, and come from the same checkpoint. It reports the unbiased
pass@1 and pass@8 estimates from 16 samples.

## Learning-rate ablation

Keep `2e-5` for the main runs. For Analysis Q5, compare a separate run at
`--lr 1e-4` while holding the training data, initialization, objectives, and
evaluation seeds fixed.

## Final ablation used in the report

The completed ablation changes only the importance-weight cap from 2 to 1 on
mixed B2 Round 2. It uses the same data, 346 updates and matched held-out
sampling protocol. The learning-rate change above is an unrun alternative.
See [the submission closeout](SUBMISSION_CLOSEOUT.md) for results.

## Original NF4 runs used in the submission

The BF16 LoRA examples above are supplemental. The main 1B comparison used
`configs/bhaskera-qlora.yaml`, rank 16 and alpha 32 with attention and MLP
targets, AdamW at `2e-5`, and two epochs. The trainer's prepass forces BF16
with quantization disabled. Use the same YAML and reference settings when
creating and consuming a cache.

For R1, score Round 0 groups once with no warm-start adapter. Train DPO from
`results/pairs0.jsonl` and train both B2 variants on `results/round0.jsonl`.
For R2, collect `results/round1.jsonl` using the DPO R1 GGUF adapter, then use
`--initial-adapter results/dpo-r1 --reference base` in both prepass and training.
The fixed base reference preserves a common preference baseline across rounds.
Use the R2 **pair** cache for DPO with `--objective dpo --pairs results/pairs1.jsonl`
on fresh rollouts, and the **group** cache for corrected B2 on fresh plus stale
rollouts. Pass the appropriate cache via `--score-cache`. For the existing
equal-update fresh-only control use 346 updates. For the cap ablation retain
mixed data and set `--cap 1`. See the artifact manifest and GPU ledger for the
actual experiment files and jobs.
