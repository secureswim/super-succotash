# LDLS project handoff

Use the [submission closeout](SUBMISSION_CLOSEOUT.md) for the final results,
the [pre-GPU walkthrough](pre-gpu.md) for sampler setup, and the
[experiment runbook](experiments.md) for training and evaluation commands.
The [artifact manifest](artifact-manifest.json) records hashes for saved
inputs and outputs.

## Adapter round trip

The original QLoRA DPO adapter matched 9 of 20 greedy sequences on the Q4_K_M
base. On 459 fixed target tokens, perplexity was 1.7546 for merged
Hugging Face and 1.6739 for GGUF.

The retuned BF16 DPO adapter matched 0 of 20 on Q4_K_M and 19 of 20 on F16.
The Q4_K_M base-only control matched 0 of 20, with a mean matched prefix of
16.10% and gold perplexity of 1.5252 for Hugging Face and 1.4945 for GGUF.
Tensor comparisons matched all 224 converted tensors for each audited adapter
after accounting for the expected Llama query and key permutations.

## Results and analysis

- [Four-page report](round2-report.pdf)
- [Required held-out results and ablations](SUBMISSION_CLOSEOUT.md)
- [Round 2 DPO analysis](DPO_R2_DIAGNOSIS.md)
- [Returned result summaries](returned-results.json)
