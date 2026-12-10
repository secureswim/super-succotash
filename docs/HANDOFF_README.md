# LDLS final project handoff

> The historical notes below describe earlier experiment stages. See the [submission closeout](SUBMISSION_CLOSEOUT.md) for the completed held-out table and current checklist.

Work log for a reviewer or another assistant. This records completed work and the observed state of jobs that were started. See the [assignment audit](assignment-audit.md) for requirement-by-requirement evidence and the [repository README](../README.md) for the source layout. The handout is the six-page **Final Project: Off-Policy RL with CPU Sampling and GPU Fine-Tuning**. In the local workspace it is available as `Downloads/final-project.pdf`.

## Project and environment

- Repository: `secureswim/super-succotash`. Local working branch: `pre-gpu-integration`. The audited implementation baseline was `54296b1`. Earlier Project 0 and Project 1 repositories provided the batched CPU driver and measured hardware/roofline data.
- Model and task: Llama 3.2 1B Instruct, dense transformer, and the course's Lecture 27 campus text-to-SQL benchmark. The setup uses laptop CPU generation and verifier scoring, plus stored-token, teacher-forced training on Param Rudra with Bhaskera and SLURM.
- Local runtime: Windows, Python 3.11, Intel Core Ultra 9 185H. The Release llama.cpp CPU build uses the Project 0 checkout at `8bb3cf0d216a5ae48360179f2931daf284be4d01` with local Windows build compatibility edits. CUDA, Metal and Vulkan are disabled for the sampler. The authorized local HF snapshot was converted to F16 and the corresponding Q4_K_M GGUF. The GPU workspace used the copied HF snapshot, rollout artifacts, source archives and the shared course environment.
- Sampling contract: full-softmax sampling at temperature 1, top-k 0, top-p 1, min-p 0, repetition penalty 1, eight completions per task, at most 384 new tokens, and 4,096 context. Saved JSONL contains messages, exact prompt and completion IDs, behavior token log-probabilities, rewards, seed and sampler configuration, timings, and memory measurements. Later runs pin the HF chat-template date to `26 Jul 2024`; original prompts retain the date embedded in the saved rendered text.

## Implemented and verified

| Component | Work completed | Repository entry point |
| --- | --- | --- |
| CPU sampler | Built the llama.cpp driver with persistent token-identical prefix reuse, sequence-state copying, naive independent decode, batched decode, full-softmax sampling, and forced replay of saved completions. | [sampler/main.cpp](../sampler/main.cpp), [sampler/rollouts.py](../sampler/rollouts.py) |
| Campus and A2 | Integrated the course verifier and question-only schema pruning with transitive foreign-key dependencies and a full-schema fallback. Added a shared few-shot prefix option and logged its hash when used. | [environment/campus.py](../environment/campus.py), [environment/pruning.py](../environment/pruning.py), [configs/schema_anchors.json](../configs/schema_anchors.json) |
| Training | Implemented DPO, corrected B2 and naive B2 in PyTorch. The trainer uses stored tokens and Bhaskera PEFT construction. Added score caching, base and initial reference options, warm-start loading, fresh/stale rollout inputs, and mixed-reward filtering for current B2 training. | [training/](../training), [configs/bhaskera.yaml](../configs/bhaskera.yaml), [slurm/train.sbatch](../slurm/train.sbatch) |
| CPU checks | Reran all 21 verifier fixtures, all six Python unit tests, eight TRL comparison pairs, and two-batch smoke tests for DPO, corrected B2 and naive B2. The original and retuned C1 replays each matched 20 saved completions with zero maximum token log-probability error. Re-tokenized all 345 saved Round 0 prompts and independently rescored all 2,760 completions with zero reward changes. | [tests/](../tests), [scripts/check_prompt.py](../scripts/check_prompt.py), [audit](assignment-audit.md) |
| Round trip and metrics | Built C5 greedy agreement and fixed-target perplexity, unbiased pass@1/pass@8, token likelihood-gap and sequence ESS summaries, and basic sampler throughput summaries. | [evaluation/](../evaluation), [benchmarks/summarize.py](../benchmarks/summarize.py) |

Current C2 preferences use observed toy-bandit rewards. The original C2 test sorted action IDs, and the corrected version was committed after the original jobs. C3 matched TRL only as a reference test. C4 matched the unclipped REINFORCE gradient. Tiny CPU smoke tests had DPO step-zero loss `0.693147` and zero margin, corrected B2 zero clipping, and naive B2 initial clipping `0.6875` with unit importance weights. These are CPU fixture results. Historical GPU preflight timing requires the job evidence.

## Round 0 and calibration

| Dataset | Train tasks | Completions | Verifier accepts | Uniform groups | Length-matched pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original zero-shot | 212 | 1,696 | 198 (11.67%) | 126 (59.43%) | 94 across 73 tasks |
| Retuned zero-shot | 133 | 1,064 | 149 (14.00%) | 72 (54.14%) | 66 across 48 tasks |

Both datasets cover all 23 training templates. Tier counts are 40/50/60/62 for the original and 40/43/33/17 for the retuned set. Every uniform group had zero accepted completions. The retained pairs each use a verifier-accepted completion and a rejected completion of the same prompt, within the course miner's 1.5× character-length ratio. The original 94 pairs use 188 distinct indexed sampled completions, and the retuned 66 pairs use 132. The mixed groups contain 688 original and 488 retuned completions per B2 pass. The original B2 implementation processed all 212 original groups per pass, including uniform groups. Current filtering drops uniform groups from the B2 training batches.

The initial four-task few-shot pilot retained 0/8 correct on each task. The broader matched, train-only calibration pilot compared zero-shot and two shared examples with eight samples per task and the same per-task seeds across prompt variants:

| 40-task mix | Prompt | Uniform groups | Mean verifier reward | Pairs |
| --- | --- | ---: | ---: | ---: |
| Standard | Zero-shot | 27 | 10.3% | 14 |
| Standard | Few-shot | 31 | 7.5% | 13 |
| Retuned | Zero-shot | 22 | 15.0% | 18 |
| Retuned | Few-shot | 28 | 10.9% | 16 |

The pilot led to the full retuned zero-shot collection. The retuned training bundle matches the laptop's retuned rollouts and pairs byte for byte. No held-out rows entered either training dataset. The full datasets differ in tier mix and task count, so their reward or pair totals describe those datasets.

## GPU work completed

| Job | Work | Runtime / outcome |
| --- | --- | --- |
| 817618 | Original BF16 base teacher-forced prepass | 2m 54s, completed |
| 817620 | Original NF4 DPO first attempt | 1m 57s, failed at model load because bitsandbytes was missing |
| 818434 | Original NF4 DPO retry | 3m 17s, completed, 188 updates |
| 818436 | Original NF4 corrected B2 | 6m 05s, completed, 424 updates |
| 818437 | Original NF4 naive B2 | 6m 08s, completed, 424 updates |
| 820354 | Retuned BF16 scoring prepass | About 2m 43s, completed |
| 820355 | Retuned BF16 DPO using the group cache | 2m 40s, completed with initial score mismatch |
| 820363 | Retuned BF16 matched-score attempt | About 1s, failed because the Python command was unavailable |
| 820367 | Retuned BF16 matched-score retry | About 2m 49s, completed per ledger; adapter retrieved and converted |

[GPU budget ledger](../gpu_budget.csv) records about **28m 34s** of allocated time across the above jobs, including failures. The original launch path needed LF on the SLURM script, and installing the matching Linux bitsandbytes wheel offline addressed the initial original DPO load failure. The archived original prepass cache matches the original YAML fingerprint, covers every sampled completion and has 1,684 distinct prompt/completion keys. The original mean DPO loss fell from 0.589 to 0.120 and training pairs with positive margin increased from 64/94 to 92/94. A separate eight-task training-side pilot gave original DPO 17/32 and original corrected B2 7/32 verifier-accepted completions.

Original DPO had a first-step margin of `-0.0687994`. Corrected and naive B2 initially clipped 19.59% and 18.67%, respectively. The original prepass used BF16 and the trainable policy used NF4, so corrected B2 had a precision gap at initialization. The retuned retry used a different dataset and BF16 LoRA. Its comparison against original DPO changes both data and precision. Job 820367's actual command, scoring procedure and first-step metrics were unavailable for the audit because the Param Rudra hostname did not resolve from this workspace. The handout's overview allows BF16 or NF4 LoRA, while Part C calls the Round 1 trio QLoRA. The retuned BF16 DPO adapter is present; a retuned corrected/naive trio is not present in the audited artifacts.

## Model return and C5

Returned the original DPO, corrected B2, naive B2 and retuned BF16 DPO PEFT adapters to the laptop and converted them with llama.cpp. Compared **224/224 tensors for each adapter** against its PEFT file, including the expected Q/K row permutations and alpha 32. All matched numerically. An earlier original DPO C5 attempt produced no metrics, and the rerun completed on 10 December.

The **original QLoRA DPO** matched **9/20** greedy outputs on Q4_K_M. Perplexity on the same 459 fixed target tokens was **1.7546** for merged HF and **1.6739** for Q4_K_M GGUF. This falls short of the near-identical output agreement expected by the handout.

The C5 harness supplies identical HF-rendered prompt IDs to both engines. The HF generation configuration and llama.cpp log also agree on the three stop IDs, 128001, 128008, and 128009, and the log confirms the original DPO adapter loaded. These checks make a prompt or declared stop-token mismatch an unlikely explanation for the current result.

On identical 20 training prompts and the same 459 fixed continuation tokens, the retuned BF16 DPO produced:

| CPU base used with the same adapter | Exact greedy sequences matching merged HF | Perplexity |
| --- | ---: | ---: |
| Q4_K_M GGUF | 0/20 | 2.8138 |
| F16 GGUF | 19/20 | 3.4098 |
| Merged HF reference | Reference | 3.4123 |

The base-only Q4_K_M control also matched **0/20** greedy sequences, with **16.10%** mean matched prefix and an HF median first-split gap of **0.5088**. Eight of 20 gaps were below 0.5 and the largest was 1.1760. The base-only perplexity was **1.5252 HF** and **1.4945 GGUF**, so the lower Q4_K_M gold perplexity occurs without an adapter. The F16 diagnostic and tensor parity support the adapter conversion. The base control establishes that substantial greedy divergence occurs in the Q4_K_M path even before adding LoRA. C5's required Q4_K_M near-identical agreement remains unmet.

## Analysis and performance work recorded

- Produced an original Round 0 token likelihood-gap CSV. Independent recomputation found **2,169 of 185,332 tokens (1.1703%)** truncated at cap 2. Base-prepass sequence ESS/N was **2.222%**. That numerator is the base policy. Round 1 rescoring of stale Round 0 data is a separate measurement and is absent locally.
- Implemented and ran one-task naive, shared and schema-pruned benchmark smokes. The files use a different GGUF hash from the production base and an 8-token cap. The smoke measured 4,568 naive prefill tokens, 571 shared and 288 pruned. Serialized state fell from 18,717,796 to 9,441,056 bytes under pruning on that task. The sweep needed for final performance results is incomplete.
- Found the same-laptop Project 1 STREAM data at `c22678d`. Median per-run best Triad was **49.71 GB/s at 3 threads** and **64.95 GB/s at 4**. Laptop-wide memory, swap history and performance pinning are not verified for every past job.

## Held-out run record

The three-policy comparison used the base, original DPO and retuned BF16 DPO. It used the same 40 held-out tasks, the same Q4_K_M base, zero-shot HF prompts, and two waves of eight completions with seed bases `1000042` and `1010042`. Completed and recoverable rows from the earlier interrupted base/original comparison were validated and reused by the laptop runner. This comparison covers three policies. The assignment requires a six-policy submission table.

<!-- HELDOUT_SNAPSHOT_BEGIN -->
All three runs completed on 10 December 2026 IST. Each saved 80 task-wave rows and 640 completions. I independently recomputed both pass@k metrics from the wave JSONL files and matched the per-policy and combined metric files.

| Policy | Accepted completions | Pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| Base | 84/640 | 13.1250% | 32.2819% |
| Original NF4 QLoRA DPO | 191/640 | 29.8438% | 49.0495% |
| Retuned BF16 LoRA DPO | 98/640 | 15.3125% | 31.1667% |

The original DPO scored highest on both metrics. The retuned BF16 DPO exceeded the base at pass@1 and scored below it at pass@8. The DPO checkpoints changed both training data and precision, so the comparison does not isolate either change.

The original corrected and naive B2 checkpoints completed the same 40-task, two-wave held-out protocol. Independent recomputation matched the saved results for both policies.

| Policy | Accepted completions | Pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| Original corrected B2 | 90/640 | 14.0625% | 35.1018% |
| Original naive B2 | 89/640 | 13.9063% | 36.1725% |

Corrected B2 had one more accepted completion and a slightly higher pass@1. Naive B2 had higher pass@8. The final Part C table also requires the two Round 2 policies.

| B2 wave file | SHA-256 |
| --- | --- |
| `corrected-b2-r1-wave1.jsonl` | `4f312f3aeef45c8bc6b55a8eeb76a71369bbd7afd23c7fd5c36a7a380860aae0` |
| `corrected-b2-r1-wave2.jsonl` | `029b8540d9bd6a5fea8dac3d2ba773ca03e084da2af03627d2f4f598bdcd13f3` |
| `naive-b2-r1-wave1.jsonl` | `44a8c38b624bb85236eca09491b46dd45f0316d1cf788e2e00bda84224d5ee61` |
| `naive-b2-r1-wave2.jsonl` | `8545de19be4d125ed8b4b3da147d9b561b1333c84af5a75c73efaad01a1fc206` |

| Final wave file | SHA-256 |
| --- | --- |
| `base-wave1.jsonl` | `bbdb2f4753ebaba3132ebccd86bdfed3ebb17ccb24537fba2a538fd26564e304` |
| `base-wave2.jsonl` | `d9d3d0c133c467d29070b6e8259b9afa652b53e871a3b4e4d921f4a0ce85630b` |
| `original-dpo-wave1.jsonl` | `7f5e55cec1d3b96f9c7fc31d8d7eb2c3d2a356918c0328b734d4fa59bfa4729f` |
| `original-dpo-wave2.jsonl` | `89fdc51c05684bfdac70d3f8dedd5e5f3849aab4a8f2f69f8e0ad44e0aa2e58b` |
| `matched-bf16-dpo-wave1.jsonl` | `ae7e4c3b743fa3f8f5f35e2902ec0b6d35303722b5676bf59813e843eb74ea77` |
| `matched-bf16-dpo-wave2.jsonl` | `d7dbf889882ce4b1f9fa5b21aaf54c26da14f254cc7bfa5a77befc6e5bf8a8fe` |
<!-- HELDOUT_SNAPSHOT_END -->

Synthetic auditing reproduced acceptance of 7+9 waves, mismatched prompt sources and fractional rewards by the generic pass@k evaluator. The saved rows audited independently used eight binary outcomes, matched policy hashes and checked seeds. Score-cache validation currently omits checkpoint bytes and scoring batch shape, and the trainer skips warm-start step-zero parity. See the [audit](assignment-audit.md) for these limitations and the distinction between implementation checks and trial outcomes.

## Where to find the evidence

Raw checkpoints, model files, training records and generated rollouts are kept in the existing ignored `lab/`, `models/`, `results/`, and `build/` directories. Supply the authorized lab kit and HF snapshot to a reviewer separately. Repository-relative pointers:

| Evidence | Location in the working copy |
| --- | --- |
| Original CPU rollouts, pairs, BF16 cache and per-token ratios | `results/round0.jsonl`, `results/pairs0.jsonl`, `results/scores0.json`, `results/round0-gap.csv` |
| Retuned data, manifest and calibration | `results/round0-retuned-20261209/round0.jsonl`, `plan.json`, `calibration-1rmelhyi/{pairs0.jsonl,summary.json,calibrate.log,mine_pairs.log}` in the same directory |
| Matched calibration pilot | `results/calibration-audit-20261209/{plan.json,summary.csv}` and the paired rollout files |
| GPU transfer archives | `build/group4-code.tar`, `build/track-b-retuned-54296b1.tar.gz` |
| PEFT and GGUF | `results/{dpo-r1,corrected-r1,naive-r1,dpo-r1-bf16-matched}/`, `models/{dpo-r1,corrected-r1,naive-r1,dpo-r1-bf16-matched}.gguf` |
| C5 | `results/c5-original-dpo-q4-20261210.json`, `results/c5-dpo-r1-bf16-matched.json`, `results/c5-dpo-r1-bf16-matched-f16.json`, with worker logs adjacent |
| Completed held-out comparison and legacy chunks | `results/heldout-dpo-comparison-20261210/summary.json`, the two per-policy waves in the same directory, `results/heldout-original-dpo-20261209/`, and `build/eval_matched_dpo.py` |
| Completed original B2 evaluation | `results/heldout-original-b2-20261210/summary.json` and the four per-policy waves in the same directory |
| Benchmarks | `results/bench-{naive,shared,pruned}.jsonl`, Project 1 `results/stream_raw.csv` and `results/stream_environment.json` |

The [audit hash table](assignment-audit.md#key-local-evidence) pins the model, rollout, adapter and cache artifacts. Git commits `c0de903`, `98ecddc`, `50724c7`, `09e3cdf`, `78b9205`, `d01d4c5` and `54296b1` record uniform-group filtering, BF16 matching, seed bands, the C2 fix, prompt-date pinning, and the calibration pilot. At this handoff there were no completed fresh Round 1 rollouts, Round 2 checkpoints, full six-policy table, production benchmark sweep, final four-page report, or ten-minute talk in the audited repository.

## Round 2 preparation

The [completion plan](completion-plan.md) identifies the original NF4 QLoRA trio as the primary track, based on the original training-side pilot. The prepared fresh collector verifies all prompt IDs against the original Round 0 before accepting a chunk. The new score cache matches whole ordered scoring batches and fingerprints the local base checkpoint. The evaluator requires two equal waves of binary rewards with consistent prompts and sampling settings. CPU unit tests and all three two-batch smoke objectives passed, C3 matched TRL on eight fixture pairs, and strict reevaluation reproduced the saved base and original DPO metrics. Fresh collection has yet to start. SSH from the workspace still fails before authentication at DNS resolution, so no Round 2 SLURM jobs have been submitted.
