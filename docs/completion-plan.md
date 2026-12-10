# LDLS final project completion plan

> The historical notes below describe earlier experiment stages. See the [submission closeout](SUBMISSION_CLOSEOUT.md) for the completed held-out table and current checklist.

Status and decisions for 10 December 2026 IST. The six-page course handout governs the project. The [assignment audit](assignment-audit.md) records the detailed evidence available at that snapshot. The [handoff](HANDOFF_README.md) records the finished three-policy comparison and artifact hashes.

## Primary experiment

Use the original Round 0 set and original three NF4 QLoRA adapters for Part C. The handout explicitly calls for a QLoRA trio, the three adapters already exist, and the original training-side pilot favored DPO over corrected B2, 17/32 versus 7/32 accepted completions. Use the original DPO Round 1 adapter for fresh CPU rollouts and both Round 2 warm starts. Preserve the retuned BF16 DPO checkpoint as a supplementary comparison. It optimizes on different data and cannot isolate precision.

The original BF16 prepass and NF4 trainer had a measured initialization gap. Retain the required BF16 teacher-forced prepass and report the measured gap for both rounds. Keep QLoRA and inference settings fixed across the required comparison. Compute cache scores on the complete group for B2 and on each actual pair for DPO.

## Requirements and current evidence

| Requirement | Status | Evidence still needed |
| --- | --- | --- |
| Part A, sampler and A2 | A1 shared-prefix/batched sampling, A2 schema pruning, pinned Q4_K_M base and campus verifier exist. The earlier three-way timing run was a one-task smoke. | Matched multi-task naive/shared/pruned CPU timing, peak RSS, reward and serialized prompt KV, with same-machine STREAM data. |
| Part B, losses and CPU checks | DPO, corrected B2 and naive B2 are implemented. C1 original replay matched 20 stored completions exactly. C2-C4 are implemented and were rerun in the audit. | Keep timestamped smoke/check outputs for the exact upcoming training revision. Rerun C1 on fresh data. |
| C5 | Original DPO matched 9/20 on Q4_K_M, with fixed-target perplexity 1.7546 HF and 1.6739 GGUF. The retuned BF16 adapter matched 0/20 on Q4_K_M and 19/20 on F16. The base-only Q4_K_M control matched 0/20, with 16.10% mean matched prefix and perplexity 1.5252 HF versus 1.4945 GGUF. | Record the unmet Q4_K_M agreement criterion. Finish the adapter split diagnostics, weight-noise ratios and original DPO F16 control. |
| Part C before Round 2 | Original Round 0 has 212 training tasks, 1,696 samples, 126/212 uniform groups, and 94 length-matched pairs. BF16 prepass and three QLoRA checkpoints are available. | Original DPO fresh rollouts, calibration and pairs, followed by Round 2 prepass and warm-start jobs. |
| Part C evaluation | Base: 13.13% pass@1 and 32.28% pass@8. Original DPO: 29.84% and 49.05%. Corrected B2: 14.06% and 35.10%. Naive B2: 13.91% and 36.17%. Supplementary BF16 DPO: 15.31% and 31.17%. | Both Round 2 policy rows. Controls need the same protocol when comparing rewards. |
| Analysis and submission | Original token-gap data, data-efficiency counts and same-laptop Project 1 STREAM data exist. | Finish stale ESS, controls, benchmark and training plots, report, and talk. Capture actual GPU allocations and failed jobs in the ledger. |

## 1. CPU work in parallel

- Run original DPO C5 with `evaluation.roundtrip`, using `results/dpo-r1`, the original HF model, `models/round0-q4_k_m.gguf` and `models/dpo-r1.gguf`. The handout calls for near-identical greedy outputs. Preserve the actual number even if it misses that criterion. F16 controls can distinguish serialization errors from quantized inference differences.
- Reuse the completed original corrected and naive B2 held-out CPU runs. The waves match the base and DPO protocol with seeds 1000042 and 1010042, 40 tasks, eight samples per wave and a 384-token cap. Preserve each policy's exact adapter hash.
- Keep the Part A sweep on a quiet machine. Use the [benchmark handoff](pre-gpu.md#benchmark-and-round-0) with the exact base, one fixed training-task list in identical order, and the same threads, sample count, seeds and cap across the three modes. Use performance cores, AC power, and same-machine STREAM. Label serialized KV as a proxy and distinguish it from allocated cache and RSS.

## 2. Fresh data

Use `scripts.collect_round1` with the original `results/round0.jsonl` and `models/dpo-r1.gguf`. Reuse the original prompt date and require the exact same prompt token IDs for every task. The collector uses a separate seed range starting at 100042, eight samples per task, and atomic per-chunk output. After 212 groups verify the prompt metadata, run C1 on the first 20 completions, run the course calibration script, and mine `results/pairs1.jsonl`. Record the mixed groups, true reward-bearing completions, distinct pair members and accepted completion fraction.

## 3. Param Rudra execution

Param Rudra DNS resolution failed in the workspace before authentication on 10 December. The GPU work can start when the existing cluster connection is reachable. Verify the host and group path, current allocation/reservation, GPU type and the exact code/HF/model artifacts first. Run the two-batch CPU smoke for each objective before submitting. Use one A100 per SLURM job, at most 40 minutes, and teacher forcing on stored IDs. Record failed allocations too.

From the group project directory with the current source and the course environment loaded, prepare two BF16 caches. Use the original base as the fixed reference for both jobs. This anchors the comparison across rounds and matches the original base reference.

```bash
cfg=configs/bhaskera-qlora.yaml
init=results/dpo-r1
round1=results/round1.jsonl
pair1=results/pairs1.jsonl
pair_scores=results/round2-pair-scores.json
group_scores=results/round2-group-scores.json
submit=(sbatch --parsable --account=nsmext --reservation=bhaskera)

pair_job=$("${submit[@]}" slurm/train.sbatch --config "$cfg" --objective dpo \
  --rollouts "$round1" --pairs "$pair1" --initial-adapter "$init" \
  --prepass-output "$pair_scores")
group_job=$("${submit[@]}" slurm/train.sbatch --config "$cfg" \
  --rollouts "$round1" results/round0.jsonl --initial-adapter "$init" \
  --prepass-output "$group_scores")
"${submit[@]}" --dependency="afterok:${pair_job%%;*}" slurm/train.sbatch \
  --config "$cfg" --objective dpo --rollouts "$round1" --pairs "$pair1" \
  --initial-adapter "$init" --score-cache "$pair_scores" --output results/dpo-r2
"${submit[@]}" --dependency="afterok:${group_job%%;*}" slurm/train.sbatch \
  --config "$cfg" --objective corrected --rollouts "$round1" results/round0.jsonl \
  --initial-adapter "$init" --score-cache "$group_scores" --output results/corrected-r2
```

Check initial log-probability gaps, clipping, weights, loss finiteness and actual update counts. For stale ESS, run `evaluation.off_policy` on `results/round0.jsonl` with the new **group** cache so the numerator is the Round 1 policy. Preserve undeformed original CPU behavior log-probabilities. Record which zero-variance groups are filtered in each policy job, since the original trio had different filtering behavior.

Run a fresh-only B2 control under the same group cache with the same total update count as mixed B2. Derive that budget as twice the combined fresh and stale reward-bearing group count. Use `--epochs ceil(budget/fresh_groups)` and `--max-steps budget`, substituting integers. For the separate required own ablation, run mixed B2 with `--cap 1` and otherwise the same configuration as cap 2. Keep primary runs ahead of the controls if the GPU queue is constrained.

## 4. Finish evaluation and deliverables

Convert the Round 2 PEFT adapters with the same converter. Run the CPU held-out harness with the same task order and per-task seeds as base and Round 1. Evaluate 16 completions per task with the unbiased pass@1 and pass@8 estimators. The main table is base, DPO-r1, corrected B2-r1, naive B2-r1, DPO-r2 and corrected B2-r2. Preserve raw waves and checkpoint hashes, and report gains as measured.

| Analysis | Required evidence |
| --- | --- |
| Q1, quantization off-policy gap | The original histogram input has 185,332 tokens and 2,169 truncated at cap 2 (1.1703%). Plot it and compare observed clipping, weights, KL and held-out results for the original corrected and naive B2. |
| Q2, staleness | Round 0 sequence ESS and ESS/N under the Round 1 scorer. Compare mixed B2 with the fresh-only control at the same update budget. |
| Q3, data efficiency | Pair/member counts, mixed group counts, completion exposures and verifier reward by round. Distinguish zero reward advantage from any KL term present in the original implementation. |
| Q4, architecture and Part A | Naive/shared/pruned rollout throughput plot, prefill and decode measurements, RSS, pruning reward/KV, and a weights-only ceiling derived from STREAM. Explain the attention and MLP LoRA targets. |
| Q5, own ablation | Cap 1 versus cap 2 on the same data, initial adapter and training budget. Evaluate both with the matched held-out protocol. |

Package a runnable repo and README, recorded C1-C5, pinned manifests and hashes, and reconciled GPU ledger. The report is four pages. The talk is ten minutes on the common template. Include the sampler throughput figure, token log-ratio histogram, DPO/B2 training curves, per-round reward and uniform-group plot, stale ESS and the six-policy table.
