# DPO R2 regression diagnosis

This is the 11 December 2026 diagnostic record, reconciled with the submitted report. The recomputed summary and aggregate evidence are in [the evidence folder](evidence/dpo-r2/). Raw score traces are local artifacts listed in the manifest. The required table retains the original NF4 DPO R2 result. We did not run the proposed reference or chosen-NLL retraining variants, and Round 3 is on hold. See [submission closeout](SUBMISSION_CLOSEOUT.md) for the current status.

## 1. The problem

| Policy (Q4_K_M held-out, 40 tasks x 16 samples) | Pass@1 | Pass@8 | Correct /640 | Median tokens | 384-cap hits |
|---|---:|---:|---:|---:|---:|
| Base | 13.13% | 32.28% | 84 | 94 | 17 |
| DPO R1 | 29.84% | 49.05% | 191 | 119 | 48 |
| **DPO R2** | **2.19%** | **14.25%** | **14** | **203** | **156** |
| Mixed (corrected) B2 R2 | 20.00% | 43.09% | 128 | 120 | 119 |
| Fresh-only B2 R2 | 29.22% | 49.76% | 187 | 96 | 56 |
| Cap-1 B2 R2 | 20.16% | 45.05% | 129 | 121 | 114 |

DPO R2 setup (from `build/round2.sh`, job 820538): `--config configs/bhaskera-qlora.yaml` (NF4 QLoRA, r=16, alpha=32,
attention+MLP), `--initial-adapter results/dpo-r1`, `--reference base`, `--objective dpo`, rollouts `results/round1.jsonl`,
pairs `results/pairs1.jsonl` (106 pairs, 74 train tasks), score cache `results/round2-pair-scores.json`
(BF16 prepass, job 820536). Trainer defaults: lr 2e-5, AdamW, 2 epochs, batch = 1 pair, so 212 updates.
DPO beta = 0.1 (`training/losses.py`), loss on summed completion log-probs. NF4 log: epoch 0 loss 0.650, acc 66%,
margin 1.03; epoch 1 loss 0.061, acc 100%, margin 4.30 (beta-scaled, so about 43 nats chosen-vs-rejected separation).
BF16 re-run (job 820625, `build/bf16-supplement/`): step-0 gap 0.0, but it ended at margin 9.12, loss 1e-4. This measures fitting of the training pairs. Its held-out behavior is unmeasured.

## 2. What the brief says (final-project.pdf)
- Round 2: "Iterative DPO on fresh pairs; choose the reference (base or round-1 policy) and justify it." The base was allowed, but it must be justified.
- B1 DPO formula and "precompute pi_ref once with the adapter disabled" are implemented as written (C3 matched TRL within 1e-4).
- DPO beta and epochs are not specified; beta = 0.02 and 2 passes are given for B2 only, so DPO beta 0.1 and 2 epochs were team choices.
- Analysis Q5 (own ablation) explicitly lists "the DPO reference in round 2". The team's existing own ablation is cap 1 vs cap 2.

## 3. Checks and limitations
1. **Artifact and evaluation checks** (earlier audit, `build/audit_dpo_r2_drop.log`): all 224 R2 GGUF tensors match the PEFT checkpoint;
   base, prompts, seeds, settings and verifier match R1; rewards recompute.
2. **Inference precision**: F16 diagnostic (faster machine, Xeon Gold 6403N, rebuilt Linux sampler
   SHA `90d5ce60...`, F16 base SHA `184ebdf9...`). Verified locally with `build/verify_dpo_r2_f16.py`, log in
   `results/dpo-r2-f16-20261211/verification.log`. Coverage, prompts, seeds, settings and hashes all match; metrics recompute exactly.
   One reward "mismatch" (r2-f16 wave1 T05-02 sample 6) is a verifier-environment artifact: it uses CONCAT(), which needs
   SQLite >= 3.44. The local VM had 3.37.2, so the saved reward 1.0 stands.

   | Inference | R1 pass@1 / pass@8 | R2 pass@1 / pass@8 | R2 '=(SELECT' rate | R2 median tokens | R2 cap hits |
   |---|---|---|---:|---:|---:|
   | Q4_K_M | 29.84 / 49.05 | 2.19 / 14.25 | 0.78 | 203 | 156 |
   | F16 | 34.53 / 49.72 | 6.72 / 28.82 | 0.62 | 157 | 95 |

   On both bases the pass@1 gap to R1 stays at about 28 points. The pass@8 gap is smaller on F16, and the pass@1 gap remains. The two inference runs also used different CPU systems and sampler builds, so the absolute improvement cannot be attributed solely to F16.
3. **Training precision remains a possible contributor**: the BF16-trained R2 removes the step-0 gap (12.57 to 0) yet still reaches
   100% training accuracy with a larger margin. Its held-out evaluation (`models/bf16-dpo-r2-f32.gguf`) is NOT done yet;
   no BF16 R2 held-out results exist locally.
4. **Preference-pair checks** (`build/diag_dpo_pairs.py`): R2 pairs have no length bias toward longer chosen answers (rejected is longer in 72/106,
   by +5.9 tokens on average), no cap-truncated or unclosed answers on either side, and low chosen/rejected similarity (median 0.50).
   This is similar to R1's pairs0. Differences: chosen answers are longer (median 88 vs 53 tokens), and rejected answers are more
   often valid-but-wrong SQL ("wrong rows" 62/106 = 58% vs 37/94 = 39% in R1).

## 4. Measured mechanism: likelihood displacement

**Method.** The GPU score cache `build/round2-results/results/round2-pair-scores.json` holds per-token log-probs for all 106 R2 pairs under
DPO R1 (pi_old) and the base (ref), BF16 on A100, keyed by sha256 of `[prompt_ids, token_ids]`.
I scored the same pairs under DPO R2 on CPU: HF Llama-3.2-1B-Instruct base (`models/llama-3.2-1b-instruct`, SHA `1ff795ff...`) in FP32 with
the PEFT adapters `results/dpo-r1` and `build/round2-results/results/dpo-r2` via `peft` (torch 2.15, transformers 4.57, peft 0.22).
I validated against the cache: CPU R1 and base scores matched within 0.5 nats per sequence (max per-token gap 0.3). Scripts and raw outputs are in
`build/dpo-r2-diagnosis/` (`score_pairs.py`, `cmp_cache.py`, `analyze.py`, `r2_pairs.jsonl`, `pair_analysis.txt`).

**Result (R1 to R2, all 106 pairs):**
- Chosen (correct) sequence log-prob fell in **103/106** pairs, median **-14.1 nats** (-0.18 nats/token).
- Rejected fell in 106/106, median -46.9 nats (-0.53 nats/token). The 100% training accuracy came from pushing rejected down faster, not from raising chosen.
- Tokens shared verbatim by chosen and rejected (common prefix, 967 tokens) fell **-0.41 nats/token**. The damage is not confined to the wrong parts.
- After divergence: chosen -0.16, rejected -0.54 nats/token.
- End-of-turn at the true stop did NOT get less likely (chosen P(eot): base 0.877, R1 0.858, R2 0.937), so running past the stop is not the trigger.
- Starting point (from the cache): R1's log-ratio vs base on these R1-sampled pairs was already +9.4 (chosen) and +10.2 (rejected) nats,
  and the initial beta-margin median was -0.06 (48/106 positive). R2 therefore started far from its reference (the base), with nothing anchoring it to R1.

**Gold SQL of the 40 held-out tasks** (`score_gold.py`, `gold.jsonl`, `gold_analysis.txt`), in the format
"```sql\n<gold>;\n```" plus eot: NLL/token base 0.386, R1 0.869, R2 0.981. R2 is below R1 on 33/40 tasks (median -5.0 nats).
By tier: T1 10/10 (-8.2), T2 6/10 (-0.8), T3 7/10 (-10.6), T4 10/10 (-9.9). Caveat: the gold format differs from the policies' own style
(R1 already raised gold NLL vs base while improving reward), so treat this as a relative signal only.

**Where the probability went** (`build/diag_output_shape.py`, regexes on the extracted ```sql block):

| Samples | nested subquery | `= (SELECT` | JOIN | median SQL chars |
|---|---:|---:|---:|---:|
| Base held-out | 0.18 | 0.05 | 0.81 | 203 |
| R1 held-out | 0.40 | 0.18 | 0.34 | 151 |
| **R2 held-out (Q4)** | **0.89** | **0.78** | 0.33 | **580** |
| R2 held-out (F16) | - | 0.62 | - | - |
| Fresh-only B2 R2 held-out | 0.24 | 0.08 | 0.37 | 116 |
| R2 training chosen | 0.43 | 0.20 | 0.02 | 106 |
| R2 training rejected | 0.38 | 0.22 | 0.07 | 128 |

The `col = (SELECT ...)` habit is not preferred by the pairs (chosen 20% vs rejected 22%). R2 amplified a quirk R1 already had
(base 5%, R1 18%, R2 78%). This gives long nested queries, wrong columns, unclosed blocks and cap hits.

**Interpretation (fits the evidence, not yet tested causally).** This is over-optimised iterative DPO with likelihood displacement.
Contributing setup choices, all team decisions allowed by the brief:
1. `--reference base` while warm-starting from R1: the KL-like anchor points at the base, not R1, and the run accumulates 188 (R1) + 212 (R2) updates away from it.
2. Harder negatives: rejected answers are mostly valid SQL structurally close to chosen, so pushing them down also pushes down the shared SQL scaffolding.
3. Summed (not length-normalised) log-prob loss, beta 0.1, 2 epochs, batch 1, only 106 pairs, ending at loss 0.06 (NF4) or 1e-4 (BF16).

The data are usable: fresh-only B2 R2 started from the same R1 adapter on the same round-1 rollouts and reached 29.22% / 49.76%.

## 5. Round 2 B2 results (verified the same session)
Returned from the faster machine (same Xeon, rebuilt sampler SHA `c81d1b98...`; R1 and DPO R2 rows used the laptop's Windows sampler, so disclose
cross-machine comparisons). `build/verify_round2_b2.py` checked coverage, prompts, seeds, settings, adapter hashes vs
`build/round2-cpu-handoff/manifest.json`, re-scored rewards and recomputed pass@k, with 0 problems.
Files: `results/cpu-20261210-evening/{corrected,fresh,cap1}-r2-*`, `round2-b2-verification.log`, `round2-b2-paired-comparison.txt`;
originals in `build/round2-cpu-returned/`. `scripts/round2_report.py` regenerated `docs/round2-report.pdf`; the previous PDF is backed up at
`build/round2-report-before-b2.pdf`. The four-page report includes both comparisons.
Paired per-task bootstrap (10k): fresh minus mixed +9.22 pp pass@1 [CI +4.69, +14.53], +6.68 pp pass@8 [+1.53, +13.39];
cap1 minus cap2 +0.16 [-2.03, +2.50] and +1.96 [-2.84, +7.48], so no detectable cap effect.

## 6. Proposed follow-ups (not run)
These proposals are outside the submitted work. The cap-1 versus cap-2 comparison is the completed assignment ablation.
- **A: dpo-r2-refr1**: same as BF16 DPO R2 (config and flags of job 820625; find them in `build/bf16-supplement/` and `build/round2.sh`)
  but `--reference initial` (R1 as reference). A new prepass is needed because the cache identity includes the reference.
  This is the brief's Q5 ablation "DPO reference in round 2".
- **B: dpo-r2-refr1-nll**: A plus `--nll-weight 1.0`: DPO + 1.0 x length-normalised NLL of the chosen completion
  (RPO-style guard against chosen likelihood falling). New flag, default 0 must reproduce the current loss bit-for-bit.
- Add per-step logging of chosen_logratio, rejected_logratio and chosen_logprob_mean.
- Training-side gate before CPU eval: step-0 gap about 0, and chosen log-prob must not fall like R2 (re-run `build/dpo-r2-diagnosis/score_pairs.py`
  style scoring against the new adapters).
- Held-out: Q4_K_M protocol unchanged (40 tasks, 2 waves x 8, R1 reference seeds, T=1, ctx 4096, 384 cap, 3 threads).
  Include `models/bf16-{dpo,mixed,fresh,cap1}-r2-f32.gguf` as extra arms if their held-out results still do not exist.
- Reporting: keep the original DPO R2 row in the required six-model table and justify the base reference in the Round 2 section.
  Report A and B as a labelled Q5 ablation with paired comparisons vs DPO R1, original DPO R2 and fresh-only B2 R2. Add all jobs to `gpu_budget.csv`.

## 7. Reproduce the saved summary

With the rollout and score cache files from the artifact manifest in place, run `python -m scripts.summarize_dpo_r2`. This reads saved scores without training or inference. See [submission closeout](SUBMISSION_CLOSEOUT.md) for the deliverables and remaining bookkeeping.
