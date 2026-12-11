# LDLS final project

Campus text-to-SQL with Llama 3.2 1B Instruct. The CPU sampler uses llama.cpp
and Q4_K_M. BF16 teacher-forced scoring and NF4 QLoRA training run in
Bhaskera on the A100. The repository also includes the completed KTO bonus
code and the 3B rollout collector.

## Submission

Use the `main` branch as the submission link. The four-page report includes the six required held-out results and required plots. The closeout records the check outcomes and remaining course hand-in items.

| Item | Location |
| --- | --- |
| Four-page report | [round2-report.pdf](docs/round2-report.pdf) |
| Results, limitations and remaining checklist | [SUBMISSION_CLOSEOUT.md](docs/SUBMISSION_CLOSEOUT.md) |
| DPO R2 diagnosis and audit trail | [DPO_R2_DIAGNOSIS.md](docs/DPO_R2_DIAGNOSIS.md) · [score evidence](docs/evidence/dpo-r2/) |
| Ten-minute talk draft | Local file `docs/ldls-talk-draft.pptx`. See the artifact manifest for its hash. |
| GPU accounting | [gpu_budget.csv](gpu_budget.csv) |
| Result and artifact hashes | [artifact-manifest.json](docs/artifact-manifest.json) · [returned-results.json](docs/returned-results.json) |

All six required held-out evaluations are complete. The report gives the measured C5 agreement and perplexities. The ten-minute talk draft has speaker notes. Apply the course template and enter the team details before hand-in.

### Llama 3.2 3B bonus

On 40 held-out tasks with 16 samples each, the 3B Q4_K_M base scored 34.69% pass@1 and 78.04% pass@8 (222/640 correct). The DPO adapter scored 22.66% and 28.50% (145/640). DPO reduced pass@1 by 12.03 percentage points and pass@8 by 49.54. See [verified metrics](docs/returned-results.json).

## Code and experiment archives

| Work | Entry point on main |
| --- | --- |
| CPU sampling, schema pruning and replay | [Sampler](sampler/) and [benchmarks](benchmarks/) |
| DPO, corrected B2 and naive B2 | [Training](training/) and [Slurm launchers](slurm/) |
| Held-out evaluation and C5 | [Evaluation](evaluation/) and [experiment runbook](docs/experiments.md) |
| KTO bonus | [KTO training](kto/) |
| Llama 3B bonus | [Rollout collector](bonus_llama_3b/) and [returned metrics](docs/returned-results.json) |
| Asynchronous B2 bonus | [Pilot results and workflow](async_round2/README.md#end-to-end-pilot). Two updates, four held-out tasks, and a verified adapter feedback loop. |

Use `main` for the consolidated project. The original feature and handoff branches retain the development history. The [3B Round 0 rollout artifact](https://github.com/secureswim/super-succotash/blob/a8366bc88af0746d5ccf26c80aa33d278ff9a751/bonus_llama_3b/results/round0.jsonl) stays at its pinned source commit, alongside the original collector history.

## Reproduce

1. Follow [pre-GPU setup](docs/pre-gpu.md) to build the sampler, obtain the
   authorized model and lab assets, collect training rollouts and run C1–C4.
2. Follow the [experiment runbook](docs/experiments.md) for scoring, both
   NF4 QLoRA training rounds, adapter conversion, C5 and the exact held-out sampling settings.
3. Restore the local artifacts in the manifest to the listed paths. Large
   model weights, GPU caches and rollouts stay outside Git. The manifest
   records their SHA-256 digests and the returned archive provenance.
4. Run the checks and regenerate the report from the saved results:

       python -m unittest discover -s tests
       python -m scripts.summarize_dpo_r2
       python scripts/round2_report.py

   The diagnosis summary uses local token log-probability traces from the manifest and does not
   load a model. The public repo includes the aggregate evidence. Report generation requires NumPy and Matplotlib.

The CPU batching implementation builds on Project 0's
[two-prompt driver](https://github.com/secureswim/efficient-attention).
