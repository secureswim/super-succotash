# LDLS final project completion plan

Status snapshot, 10 December 2026 IST. The course handout is the authority for Parts A–C and the submission checklist. This plan uses the existing Llama 3.2 1B Instruct checkpoint, campus SQL verifier, and laptop llama.cpp sampler.

## Main experiment

Use the completed **retuned, zero-shot Round 0** for all three main Round 1 objectives. Use the same original HF snapshot and Q4_K_M base on the CPU. Freeze the task list, prompt template, sampler settings, and evaluation seeds before using any held-out results.

Use **matched BF16 LoRA as the proposed primary training configuration**. This follows the handout's overview and its BF16 definition of the B2 round-start policy. Part C specifically names QLoRA, so record the discrepancy and seek the course staff's interpretation. If they require NF4 QLoRA, use one NF4 configuration for all three main objectives and follow their interpretation of the required BF16 score prepass and round-start probabilities. Measure and disclose the initial precision gap if those differ from the trainable policy. Preserve the original QLoRA trio as a historical comparison in either case. The two existing DPO runs changed both data and precision, so their difference cannot isolate the effect of either change.

## What we can reuse

| Work | State and reuse decision |
| --- | --- |
| CPU sampler and verifier | Implemented A1 shared-prefix reuse, sequence-state copying, batched decode and token log-probabilities. A2 schema pruning is implemented. The timing files cover only one task per mode. Keep the sampler and finish a controlled sweep. |
| Original experiment | 212 training groups, 1,696 completions, 94 pairs, BF16 score coverage for all completions, and all three NF4 Round 1 adapters. Keep the artifacts and logs. Corrected B2 clipped 19.59% at step zero. The original DPO C5 run produced no result. |
| Retuned Round 0 | 133 training groups, 1,064 completions, 66 length-matched pairs, 54.1% uniform groups, and 14.0% mean verifier reward. All 133 prompt token sequences matched HF. C1 replayed 20 stored completions with zero maximum log-probability error. Reuse these inputs. |
| Current CPU correctness | C2–C4, the eight-pair TRL comparison and the two-batch DPO smoke test passed in the audit. The original C2 preference fixture was corrected after the original run. Save timestamped checks on the exact revision before each new submission. |
| Retuned BF16 DPO | PEFT and GGUF artifacts are present. Job 820367 is recorded as completed. Recover its job command, logs and reference-cache provenance before using it as the primary DPO row. The earlier group-cache attempt recorded a score mismatch. |
| C5 | New DPO on Q4_K_M matched 0/20 exact greedy sequences. HF/GGUF perplexity was 3.4123/2.8138 on the same 459 tokens. F16 diagnostic is running. Original DPO has no completed C5 result. |
| Active held-out run | At the snapshot, the base and original DPO each had 64/80 verified task-wave rows and BF16 DPO had 56/80. Let the run finish. Reuse matching rows by checkpoint, task, settings and seed. Keep historical DPO results out of the main six rows unless that exact policy qualifies for the chosen track. |
| Cluster and budget | The current workspace could not resolve the Param Rudra hostname. Restore access through the team's existing cluster connection. The ledger records about 28m 34s of allocated GPU time, including failures. Reconcile actual allocations against SLURM accounting. |

## 1. Verify the configuration and diagnose C5

1. Preserve both training tracks and the current evaluation chunks. Record the Git and llama.cpp revisions, HF checkpoint hashes, GGUF and adapter hashes, task lists, seeds, YAML, launch commands, stdout, and SLURM accounting. Recover jobs 820354, 820355 and 820367 and the original job logs. Check the CPU preflight, actual trainer dtype, step-zero scores and completed epochs.
2. Finish the current F16 diagnostic. On the same 20 training-side prompts, compare identical tokenized inputs, EOS/EOG handling, and greedy outputs for merged HF, F16 GGUF with the adapter, and Q4_K_M GGUF with the adapter. Include base-only controls and inspect the first divergent token and its top-logit gap. Score the same fixed target tokens in both engines. Check tensor mapping, adapter scale, and base identity if F16 also diverges.
3. Report the Q4_K_M procedure and raw sequence agreement as C5. F16, first-token agreement and SQL-equivalence checks are diagnostics. If the verified Q4_K_M path continues to diverge, report the actual result and document the limiting cause or remaining uncertainty. The handout describes merge-and-requantize for adapters that do not convert. Any diagnostic alternative to the prescribed path needs its own label and results. If the deployable model changes, rerun affected rollouts and metrics under its new hash.
4. While cluster access is being restored, prepare the benchmark manifest, reproducible CPU checks, evaluation manifest and report structure. Use an idle machine for published timing runs.

## 2. Complete a matched Round 1 and select the CPU policy

1. Run C1–C4 and two-batch CPU smoke tests on the exact code to be submitted. For every GPU job use Bhaskera and SLURM, one A100 and a wall limit of at most 40 minutes. Training and prepasses use stored completions with teacher forcing. Count failed jobs in the budget.
2. Precompute scores for all 1,064 completions. Use the same base and precision for reference scoring across the primary runs, with the adapter disabled for the base reference. Use the same prompt, token order and batch shape as the relevant training path. Preserve the complete group cache for B2 and the analysis. If 8-way scoring and 2-way DPO scoring produce different numerics, compute and retain a pair-shaped DPO reference cache once.
3. Reuse job 820367 if the recovered command, data, cache, initial state and metrics meet this configuration. Otherwise rerun DPO. Train corrected B2 and naive B2 from the same initialization and data with two passes and the same filter and optimization settings. Use the handout's B2 defaults of epsilon 0.2, cap 2, and KL coefficient 0.02. Record exactly which groups and completions enter loss and KL computations.
4. With a matched BF16 initialization, verify DPO starts near loss ln(2) and margin zero and corrected B2 starts with ratios near one and zero clipping. The repository's 1e-3 initial per-token log-probability warning is a debugging threshold for the matched path. The handout separately specifies 1e-3 for CPU C1. Naive B2 uses the behavior-policy probabilities in the clip ratio, so initial clipping is an expected measurement. Compare these conditions on real batches before spending a full run.
5. Convert the Round 1 adapters and run C5 for the candidates used for selection. Compare DPO and corrected B2 with the same fixed training-split validation tasks outside the main training groups, covering templates and tiers where possible. Use matched seeds and verifier-scored pass@1, with pass@8 as a predeclared tie-break. Freeze the winner without using held-out results.

## 3. Collect fresh rollouts and finish Round 2

1. Use the selected adapter to collect fresh CPU data on the same retuned training task list, eight completions per task, with a disjoint seed range. Parameterize the existing resume helper for the explicit Round 0 input, adapter and output directory. It currently points at the original data and adapters. Validate each resumed chunk by task order, seeds, hashes and sampling parameters. Run the verifier, check C1 on fresh data, calibrate and mine fresh pairs.
2. Teacher-force both fresh and stale samples under the frozen Round 1 policy for the new round-start probabilities. Use the original base as the frozen reference for both objectives. This keeps the KL anchor fixed across rounds and makes the iterative DPO reference choice explicit. Keep old CPU behavior log-probabilities attached to their own samples.
3. From the same Round 1 adapter, train iterative DPO on the fresh pairs and corrected B2 on fresh plus stale groups. Use the new round-start cache for both fresh and stale B2 weights. Record the data mix and effective sample counts. Run one fresh-only B2 control at a matched update budget to assess the effect of stale data. Run a separate corrected-B2 cap ablation, cap 1 versus the default cap 2, holding the rest of the Round 1 settings fixed.
4. Convert both required Round 2 adapters, check load and prompt parity on CPU, and retain exact provenance for evaluation.

## 4. Finish Part A and all held-out evaluation

- **Part A.** Compare naive independent decoding, A1 shared-prefix decoding, and A1 plus schema pruning on the same tasks, order, seeds, and worker hardware settings. Use a multi-task sweep so it exercises cross-task prefix reuse. Log rollouts/hour, prefill tokens/task, decode tokens/s, peak RSS, verifier reward, and active or serialized KV size with the measurement defined. Report KV allocation separately if it stays fixed. Run plugged in, on performance cores in performance mode, and repeat any run that swaps. Use same-machine Project 1 bandwidth and roofline data to explain the measured batched speedup. Disclose if timing includes worker start-up.
- **Held-out.** Evaluate **base, DPO-r1, corrected B2-r1, naive B2-r1, DPO-r2, and corrected B2-r2**. Use the full 40-task held-out set and two independent waves of eight samples per task, 640 completions per policy. Use matched per-task seeds across policies and the same prompt, Q4_K_M base, tokenizer date, verifier and sampling settings. Resume only verified matching chunks. Compute unbiased pass@1 and pass@8 from all 16 samples per task and paired task-level deltas against base. Report weaker or inconclusive results as measured. Apply the same protocol to controls used for held-out comparisons.

## 5. Package the submission

| Analysis item | Evidence to produce |
| --- | --- |
| Quantization and naive B2 | Round 0 token log-ratio histogram, fraction truncated at cap 2, and corrected-vs-naive curves for clipping, mean weight and KL. Compare held-out reward and training behavior. |
| Staleness | Sequence-level ESS and ESS/N for stale Round 0 under the Round 1 policy. Compare with the fresh-only control at the documented update budget. Discuss per-token truncation separately from the sequence-level ESS. |
| DPO and B2 data efficiency | Count contrast pairs, distinct completions, actual reward-bearing groups, and update exposures. Keep train-reward and uniform-reward plots per round. Report how uniform groups affect both the reward term and KL. |
| Architecture and A2 | Sampler throughput figure, benchmark table, pruning reward and KV comparison, and Project 1 roofline explanation. Document attention and MLP LoRA targets and distinguish measured effects from rationale. |
| Own ablation | Cap 1 versus cap 2 with weight, clipping, KL and reward measurements. |

Deliver the reproducible repository with runnable C1–C5, verified artifact hashes, the GPU ledger and README. The report is four pages and the talk is ten minutes using the common slide template. Include the six-policy table, sampler plot, training curves, token log-ratio histogram, per-round reward and uniform-group plot and stale-data ESS. Confirm the submission can be reproduced from the documented commands and that the results match the named checkpoints.

**Critical path:** configuration and C5 diagnosis → matched Round 1 and training-side selection → fresh CPU rollouts → Round 2 GPU jobs → six-policy CPU evaluation → final report. Benchmarking, log recovery, and plot scaffolding can proceed in parallel. The handout estimates 30–90 minutes for a CPU rollout round and 20–45 minutes per evaluated policy. Use these for planning and split independent CPU runs across available team machines, keeping benchmarks isolated.
