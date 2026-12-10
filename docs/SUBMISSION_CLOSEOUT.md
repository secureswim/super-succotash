# LDLS submission closeout

The required held-out table is complete. The returned Round 2 B2 results match the archived prompt tokens, seeds, sampling settings and checkpoint hashes. The SQL verifier reproduced every returned B2 reward. All three B2 arms use the same 40 held-out tasks and 16 samples per task as the other policies.

## Required Q4_K_M held-out evaluation

| Policy | Pass@1 | Pass@8 |
| --- | ---: | ---: |
| Base | 13.13% | 32.28% |
| DPO R1 | 29.84% | 49.05% |
| Corrected B2 R1 | 14.06% | 35.10% |
| Naive B2 R1 | 13.91% | 36.17% |
| DPO R2 | 2.19% | 14.25% |
| Corrected B2 R2, mixed | 20.00% | 43.09% |

## Analysis and supplemental runs

- **Staleness.** Fresh-only B2 R2 reached 29.22% / 49.76%. At the same 346 updates, mixing in stale groups reduced pass@1 by 9.22 percentage points and pass@8 by 6.68 points. The mixed and fresh-only conditions also differ in how often fresh groups are revisited. Stale sequence-level ESS was 4.04 / 1,696 (0.238%), compared with 51.38 / 1,696 (3.03%) for fresh data. The cap limits each token's contribution even when multiplication across a whole sequence concentrates weights.
- **Own ablation.** Changing only the importance cap from 2 to 1 in mixed B2 R2 gave 20.16% / 45.05%, gains of 0.16 and 1.96 percentage points. Treat the small pass@1 difference as descriptive. The KL term is independent of that cap.
- **Naive comparison.** At R1, naive B2 trailed corrected by 0.16 points at pass@1 and led it by 1.07 at pass@8. Mean clipping was 26.66% versus 25.47% and mean sampled KL was 2.40 versus 2.47. Round 0 per-token truncation at cap 2 was about 1.17%.
- **Data use.** Round 0 had 94 length-matched preference pairs using 188 distinct completion positions versus 688 for B2. Round 1 had 106 pairs using 212 positions versus 696 for B2. The B2 counts are the completions in mixed-reward groups. Round 1 DPO achieved better held-out scores while using fewer completion positions.
- **DPO R2.** Fixed-score replay found that 103/106 chosen responses lost likelihood (median -14.1 nats), while rejected responses fell by a median 46.9 nats. This supports likelihood displacement during preference fitting. The reference choice remains an untested causal explanation. The Q4 R1-to-R2 drop persisted on F16 (R1 34.53% / 49.72%, R2 6.72% / 28.82%). The F16 table uses rewards recorded by the archived runner. Local replay disagreed on one R2 F16 answer because the local SQLite build lacks CONCAT. This affects only a supplemental row. The fixed base reference anchors the preference margin to the same model across rounds.
- **KTO bonus complete.** 35.00% / 49.32%, versus DPO R1's 29.84% / 49.05% on paired prompts and seeds.
- **3B bonus partial.** NF4 QLoRA training and GGUF adapter conversion completed. No 3B held-out results were available at closeout. Round 3 is on hold. The asynchronous evaluation and supplemental BF16 held-out suite are excluded from final claims. No new model runs are planned.

## Assignment check

| Item | Closeout status |
| --- | --- |
| Part A | Shared prefix and batched decoding, structure-aware pruning, naive comparison, throughput, prefill, decode, RSS, serialized KV and roofline measurements reported. |
| Part B | DPO, corrected B2 and naive B2 implemented. Archived C1–C4 checks passed. |
| C5 | Measured on Q4_K_M via GGUF adapter, **9/20 exact greedy matches**, perplexity 1.7546 HF and 1.6739 GGUF. The near-identical agreement criterion was **not met**. Supplemental F16 agreement is for the retuned BF16 DPO R1 adapter and is separate from this criterion. |
| Part C and analysis | Both rounds, all six held-out rows and both analysis controls complete. Round 1 used 184 laptop and 28 lab desktop groups. The returned R2 B2 evaluation used a CPU Xeon. Disclose the hardware relative to the brief's laptop wording. |
| Repository | Rerun entry points are in the README. The artifact manifest records hashes for local results that are ignored by Git. |
| Report | Four-page report based on verified results and archived logs. |
| Talk | Ten-minute draft with speaker notes at local path `docs/ldls-talk-draft.pptx`. The common course template was unavailable. Apply it before submitting the slides. |

## Items still left

1. Record the completed 3B scoring and successful training elapsed times from Slurm if available. Job 820681 is the training retry. Job 820679's failed 2:08 is now logged. The recorded 95.63 GPU-minutes is a lower bound until the missing 3B accounting is added. Keep the bonus provisional in the absence of its returned evaluation.
2. Fill group and presenter details and apply the course's common slide template. Rehearse with the speaker notes.
3. Submit the `submission/ldls-final` branch, four-page report and slides through the course's usual process. The course submission itself must still be made.

No required experiment needs to be started for this closeout. C5's unmet criterion remains a reported finding.
