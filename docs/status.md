# LDLS final project status

> The historical notes below describe earlier experiment stages. See the [submission closeout](SUBMISSION_CLOSEOUT.md) for the completed held-out table and current checklist.

Updated 9 December 2026. The base model is Llama 3.2 1B Instruct. We use
llama.cpp Q4_K_M on the CPU, the Lecture 27 campus SQL verifier to score queries,
and BHASKERA with QLoRA on Param Rudra.

## Code map

| Area | Files and purpose |
| --- | --- |
| CPU sampling | [`sampler/main.cpp`](../sampler/main.cpp) implements shared-prefix prefill, batched decode, and token log-probabilities. [`sampler/rollouts.py`](../sampler/rollouts.py) renders questions, runs the worker and verifier, saves JSONL, and replays samples for C1. |
| Prompts and schema | [`environment/campus.py`](../environment/campus.py) loads the local Lecture 27 kit. [`environment/pruning.py`](../environment/pruning.py) and [`configs/schema_anchors.json`](../configs/schema_anchors.json) implement the schema-pruning experiment. [`configs/campus_few_shot.md`](../configs/campus_few_shot.md) holds the optional worked examples. |
| GPU scoring and training | [`training/train.py`](../training/train.py) is the entry point. [`training/engine.py`](../training/engine.py) runs teacher forcing and the optimizer. [`training/losses.py`](../training/losses.py) implements DPO, corrected B2, and the naive variant. [`training/scores.py`](../training/scores.py) stores and validates the BF16 score cache. |
| Cluster launch | [`configs/bhaskera.yaml`](../configs/bhaskera.yaml) sets model and LoRA options. [`slurm/train.sbatch`](../slurm/train.sbatch) requests a GPU and invokes the training entry point. |
| Evaluation | [`evaluation/roundtrip.py`](../evaluation/roundtrip.py) runs C5. [`evaluation/off_policy.py`](../evaluation/off_policy.py) measures likelihood gaps and effective sample size. [`evaluation/pass_at_k.py`](../evaluation/pass_at_k.py) scores held-out rollouts. [`benchmarks/summarize.py`](../benchmarks/summarize.py) summarizes CPU timing runs. |
| Reproduction | [Pre-GPU walkthrough](pre-gpu.md), [experiment runbook](experiments.md), and the checks in `tests/` and `scripts/`. |

The course kit lives in local `lab/`. Its `tools/calibrate.py` and
`tools/mine_pairs.py` handle calibration and preference pairing. The laptop
helper `build/collect_round1.py` splits fresh collection into restartable batches.
The runbook covers the portable `python -m sampler.rollouts` entry point and its
options. Local build products, models, logs, and data are ignored by Git.

## Completed work

- Built the CPU sampler, converted the matching HF base model to Q4_K_M, and
  checked the prompt tokens against the HF tokenizer. The campus verifier passed
  21/21 tests. The local unit suite passed 6/6 tests after the few-shot change.
- Collected **212 training tasks × 8 completions = 1,696** in
  `results/round0.jsonl`. The verifier accepted 11.7% of completions and reported
  98.3% with the expected format. Preference mining produced **94 length-matched
  pairs** in `results/pairs0.jsonl`.
- Produced the unquantized BF16 teacher-forced scores in `results/scores0.json`.
  The retrieved cache covers every Round 0 completion. Its fingerprint matches
  the exact YAML bytes uploaded to the cluster.
- Completed two epochs for each Round 1 objective. The first DPO job stopped
  during model load because `bitsandbytes` was missing. Installing the verified
  Linux wheel offline under `.gpu-deps` resolved it. The Slurm script needs LF
  line endings on the cluster.

| GPU run | Slurm job | Outcome | Elapsed | Steps |
| --- | --- | --- | --- | ---: |
| BF16 prepass | `817618` | Completed | 2m 54s | — |
| DPO first attempt | `817620` | Failed at model load | 1m 57s | — |
| DPO retry | `818434` | Completed | 3m 17s | 188 |
| Corrected B2 | `818436` | Completed | 6m 05s | 424 |
| Naive policy gradient | `818437` | Completed | 6m 08s | 424 |

The five jobs used **20m 21s** of allocated A100 time in total. The
[GPU budget ledger](../gpu_budget.csv) uses job-log dates in India time and
decimal minutes. DPO mean loss went from 0.589 to 0.120. The share of training
pairs with a positive margin rose from 64/94 to 92/94. Both policy-gradient runs
had their largest estimated KL spike at step 56 of the first epoch and finished
with finite losses. These figures describe training behavior.

All three PEFT adapters were retrieved to `results/{dpo,corrected,naive}-r1/`
and converted to `models/{dpo,corrected,naive}-r1.gguf`. On an eight-task
training-side pilot with four completions per task, DPO scored **17/32** and
corrected B2 scored **7/32**. This is a historical comparison of the original
adapters. Selection for the fresh rollouts will use the revised Round 1 runs.
C5 was interrupted before it wrote a result. The full fresh rollout has yet to
start.

The audit found a first-step DPO margin of `-0.0687994`, corrected B2 clipping of
`19.59%`, and naive B2 clipping of `18.67%` in the original jobs. Corrected B2 and
DPO saw a BF16 reference and an NF4 current policy. The updated config uses BF16
LoRA and needs a new score cache. The naive objective still uses CPU behavior
probabilities in its clipping ratio. Policy-gradient training now filters
uniform-reward groups. This keeps 86 of the original 212 groups, including when
the same filter runs on mixed fresh and stale inputs.

New HF prompts and C5 use the pinned chat-template date `26 Jul 2024`. The
sampler records this date. The original Round 0 rows retain their saved prompt
IDs and are still valid for training and replay. The prompt checker reads the
rendered date from older rows when date metadata is absent.

## Open calibration issue

The assignment suggests retuning tiers or adding shared few-shot examples when
about 60% of groups have uniform rewards. Round 0 had **126/212 (59.4%)** groups
with uniform rewards, all at **0/8**. The all-wrong rates were about **72% in
tier 3** and **90% in tier 4**. The other **86** groups had both correct and
incorrect answers. An all-wrong group yields no DPO pair and zero normalized
reward advantage for B2. The KL term can still contribute to the policy-gradient
loss.

The sampler now accepts `collect --few-shot configs/campus_few_shot.md`.
It inserts two worked SQL examples in the shared prefix and logs the actual
messages and the example file's SHA-256. The matched pilot used the same
zero-shot seeds and eight samples each for `T15-01`, `T15-02`, `T24-01`, and
`T24-02`. All four stayed at **0/8**. The logged prompts matched HF tokenization.
The pilot covers two query templates and gives no evidence to adopt this prefix
for production collection. Pilot output is in `results/few-shot-pilot-tier3.jsonl`
and `results/few-shot-pilot-tier4.jsonl`.

The broader audit used two matched prompt arms and two 40-task training mixes.
The standard mix had 8, 9, 11, and 12 tasks across tiers 1–4 and covered all
23 training templates. The retuned mix used 12, 13, 10, and 5. Both arms used
eight samples per task and matching task seeds. All 212 original Round 0 rows
had pruning disabled. The largest few-shot prompt plus all eight generations
required 3,838 context tokens, within the 4,096-token limit.

| Mix | Prompt | Uniform groups | Mean reward | Length-matched pairs |
| --- | --- | ---: | ---: | ---: |
| Standard | Zero-shot | 27/40 (67.5%) | 10.3% | 14 |
| Standard | Few-shot | 31/40 (77.5%) | 7.5% | 13 |
| Retuned | Zero-shot | 22/40 (55.0%) | 15.0% | 18 |
| Retuned | Few-shot | 28/40 (70.0%) | 10.9% | 16 |

Retuned zero-shot is the recommended setup for the next full CPU calibration.
The pilot puts it two groups below 60%, so check the rate again on the full
revised dataset before training. The per-tier counts and experiment manifest
are in `results/calibration-audit-20261209/summary.csv` and `plan.json`.

## Remaining work

1. Regenerate and calibrate Round 0 with the recommended zero-shot tier mix.
   Mine its pairs and rerun the BF16 score prepass after approval. Train all
   three Round 1 methods on the resulting dataset.
2. Complete C5 for the selected adapter, recording greedy agreement and fixed-target
   perplexity. Collect the fresh rollouts and mine new pairs for Round 2. Score
   fresh and stale data under the new initial policy before training iterative
   DPO and corrected B2.
3. Run held-out pass@1 and pass@8 for all six policies. Finish the full CPU
   benchmark sweep across naive, shared-prefix, and schema-pruned prompts. The
   current timing files contain one task per mode. Finish the stale-data ESS
   analysis, ablation, and report.

## Artifact checksums

| Local path | SHA-256 |
| --- | --- |
| `models/round0-q4_k_m.gguf` | `afaa38ed9a9e3d0eea5e971aa7d599f53f8553e075e98b71759da738723de928` |
| `results/round0.jsonl` | `d0f3f120e8e87af18cdf0a15a0ad7a8f5c02c2db16be9595038edfec7156db38` |
| `results/pairs0.jsonl` | `3b60dfce94ba70872e639910a837831ebed4c41a87841142537f86fb15fb4c37` |
| `results/scores0.json` | `86d2efbee3cc618c00687fc324b0a133ffcd5870f7b0eec8b0e892628dbbbe6e` |
| `results/dpo-r1/adapter_model.safetensors` | `b6d59b032ba6d9a3508b14bd35dfef0fcb15e37469171177e97aa7a52485818f` |
| `results/corrected-r1/adapter_model.safetensors` | `a3c0e11769ff07638cc08506120f72efc0f3a86f2c93978f0f67c610cd4eec94` |
| `results/naive-r1/adapter_model.safetensors` | `3da1e429a89ccbfdb952131a71754d8fbdeb059765c665dee06966c490a0cfa6` |
