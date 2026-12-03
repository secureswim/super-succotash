# LDLS final project

CPU sampling with llama.cpp and off-policy fine-tuning with Bhaskera.

## Planned pre-GPU work

| Owner | Workstream | Checks |
| --- | --- | --- |
| secureswim | Matching GGUF, shared-prefix CPU sampler, token log-probabilities, domain-aware optimization, and benchmarks | C1 and sampler measurements |
| vaiiishhh | DPO, corrected and naive policy gradient, and the Bhaskera training path | C2–C4 and two-batch CPU smoke tests |
| Both | Rollout format, Lecture 27 verifier integration, round-0 calibration and pair mining, and cross-review | Reproduce the pre-GPU workflow from a fresh checkout |

The target is an approximately equal split of substantive work. Each contributor commits their own work and co-authors shared changes when applicable. Contribution summaries will reflect completed work.
