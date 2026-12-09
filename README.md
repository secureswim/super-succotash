# LDLS final project

CPU rollout collection with llama.cpp and off-policy fine-tuning with Bhaskera.
See the [pre-GPU walkthrough](docs/pre-gpu.md) for build, collection, verification,
and CPU checks. The [experiment runbook](docs/experiments.md) covers scored
prepasses, both training rounds, adapter conversion, C5, and held-out evaluation.
See the [project status](docs/status.md) for the code map, verified results,
calibration issue, and remaining work.
The [handoff README](docs/HANDOFF_README.md) records the experiment history,
verified results, and local evidence paths for review.

| Planned owner | Workstream |
| --- | --- |
| secureswim | CPU sampling, C1, and performance measurements |
| vaiiishhh | RL losses, Bhaskera integration, C2â€“C4, and training smoke tests |
| Both | Campus verifier, rollout contract, calibration, and cross-review |

The planned ownership describes workstreams. Record completed contributions based on
implementation, testing, and review. The CPU batch machinery builds on Project 0's
[two-prompt driver](https://github.com/secureswim/efficient-attention).
