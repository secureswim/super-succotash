# LDLS handoff for Claude

> Historical snapshot. See [submission closeout](SUBMISSION_CLOSEOUT.md) for returned results and final status.

Snapshot for 11 December 2026 IST. Read this first. The priority is to finish the required assignment using saved artifacts and results from the faster machine. Keep responses and tool use brief. Avoid rerunning completed jobs. Update the report as verified results arrive, and keep supplemental results separate from the required six-model table.

## Workspace

- Windows repo: `C:\Users\Siddharth\ldls-project\Slakshna\super-succotash` (GitHub `secureswim/super-succotash`). Active branch `c5-diagnostics`, HEAD `f268eef`. There are existing uncommitted report, audit, ledger, and diagnostic changes. Preserve them and do not push without instruction.
- Paths below are repo-relative unless absolute. `build/`, `models/`, `results/`, and `lab/` contain important local artifacts. A Git checkout alone will not contain them.
- Brief: `C:\Users\Siddharth\Downloads\final-project.pdf`. Draft: `docs/round2-report.pdf`. Regenerate with `python scripts/round2_report.py` from the repo after inspecting its expected filenames. It is a working four-page report. Final report and ten-minute talk are pending.
- Prior `docs/HANDOFF_README.md`, `docs/assignment-audit.md` and `docs/completion-plan.md` contain useful history and stale status sections. Use live result files and this snapshot for current status.

## Required held-out results

| Policy | Pass@1 | Pass@8 |
| --- | ---: | ---: |
| Base, 1B Q4_K_M | 13.125% | 32.282% |
| Original QLoRA DPO R1 | 29.844% | 49.050% |
| Corrected B2 R1 | 14.063% | 35.102% |
| Naive B2 R1 | 13.906% | 36.172% |
| DPO R2 | 2.188% | 14.250% |
| Mixed corrected B2 R2 | Pending returned files | Pending returned files |

The protocol is 40 held-out tasks, two waves of eight samples per task, matched prompts and seeds, three threads, context 4096, a 384-token cap, and unbiased pass@k. R1 results are in `results/heldout-dpo-comparison-20261210/` and `results/heldout-original-b2-20261210/`. DPO R2 finished both waves under `results/cpu-20261210-evening/`. Recomputed rewards agree with the saved files. The BF16 DPO R1 retuned run is supplemental (15.313% / 31.167%).

## What to do next

1. Get the faster-machine results. `build/round2-cpu-handoff.zip` covers `corrected-r2`, `fresh-r2`, and `cap1-r2`. Request corrected B2 first to finish the required table. Each arm returns two wave files and one metrics file under its `outputs/` subdirectory. No returned results were seen locally at this snapshot. Verify task coverage, rewards, hashes and sampling protocol before copying files into `results/cpu-20261210-evening/`. Compare mixed with fresh-only B2 at the same 346 updates for the stale-data question, then cap 1 versus cap 2 for the ablation.
2. Finalize the report, talk, ledger and rerun instructions as results arrive. Startup and failed Slurm allocations also belong in the ledger. Check account output rather than inferring elapsed times. Keep incomplete rows marked pending.
3. KTO is finished. `results/heldout-kto-820482-pcores/comparison.json` reports **35.000% / 49.319%**, compared with DPO R1 **29.844% / 49.050%** on paired prompts and seeds. Report as bonus. Job 820482 is already in the ledger.
4. 3B bonus training and conversion are done. Job 820681 produced the adapter (187 pairs, 374 updates); earlier job 820679 failed from missing bitsandbytes. The pinned 3B rollouts are on `origin/bonus-llama3b` at `a8366bc`. `build/llama3b-cpu-handoff-820681.zip` contains the verified adapter and evaluator. The teammate has the separate 3B Q4_K_M base. Run both base and DPO per ZIP README and return both wave pairs and metrics. No 3B held-out results are local yet.
5. Full F16 diagnostic belongs on the faster machine. Send `build/dpo-r2-f16-cpu-handoff.zip` and `models/round0-q4_k_m.f16.gguf` (separate 2.48 GB file). Run both `r1-f16` and `r2-f16` per README with the existing held-out seeds. This changes inference precision with adapters held fixed. R3 rollout/training remains optional and has not started. Hold it until interpreting the R2 regression.

## Findings worth carrying into the report

- DPO R2 regression is verified. All 224 R2 GGUF tensors exactly match the PEFT checkpoint after expected layout conversion. Base, prompts, seeds, inference settings and verifier match R1. R1 to R2: correct samples 191 to 14 out of 640, median length 119 to 203 tokens, cap hits 48 to 156, unclosed SQL blocks 25 to 125. R2 fit the training pairs (100% preference accuracy in epoch two, mean loss 0.061) yet performed poorly on held-out SQL. Local four-task reference-answer pilot found lower R2 likelihood on Q4_K_M and F16. It does not establish the cause or replace full F16 evaluation. Evidence: `build/audit_dpo_r2_drop.log`, `build/dpo-r2-gold-pilot.jsonl`.
- Original R2 GPU results and logs: `build/round2-results/`; supplementary matched-BF16 jobs 820623–820628: `build/bf16-supplement/`. Same-data BF16 removed the initial cached-versus-live logprob discrepancy (DPO 12.57 to 0, B2 9.31 to 0; B2 initial clipping 17.95% to 0). Mixed B2 still had large sampled KL spikes when stale data entered. The BF16 R2 held-out evaluations are optional and pending. Stale sequence ESS is 4.04/1696 (0.238%), fresh 51.38/1696 (3.03%). Source: `build/round2-results/results/stale-ess.txt`, training logs and report generator.
- C5 Q4_K_M near-identical agreement criterion is unmet. Original DPO R1 matched 9/20 (gold perplexity HF 1.7546, GGUF 1.6739). Retuned BF16 DPO R1 matched 0/20 Q4 and 19/20 F16. Base-only matched 0/20 Q4. Report measured C5 honestly; extra diagnostics are supplemental. Evidence: `results/c5-*.json`.
- CPU benchmark is finished in `results/cpu-20261210-evening/benchmark.json` (naive 382.5, shared 1012.2, pruned 1199.7 rollouts/hour). Unit tests passed. Round 1 collection is complete at 212 groups, assembled from 184 laptop plus 28 lab desktop groups. C1 replay matched 20 samples exactly. Disclose the mixed hardware if the brief is read as laptop-only.

## Cluster access

Param Rudra SSH port 4422, group `/scratch/ldls-iiitd/ldls2026/group_4`, environment `/scratch/ldls-iiitd/ldls2026/master/env.sh`. Known Slurm account `nsmext`, reservation `bhaskera`. Workspace SSH was denied while user PowerShell SSH worked. QLoRA jobs need the group’s `super-succotash/.gpu-deps` on PYTHONPATH for bitsandbytes. 3B run directory `llama3b-gpu-a8366bc`. No more GPU submissions are needed for the items above. R3 would need a new GPU job if explicitly pursued.
