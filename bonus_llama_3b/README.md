# Llama 3.2 3B Instruct bonus rollouts

This run uses the original 212-task Lecture 27 campus text-to-SQL training
split. It samples eight zero-shot completions per task on CPU and scores them
with the course verifier. Each JSONL row records the eight texts, token IDs,
token log-probabilities, rewards, prompt, and sampler settings.

The model snapshot is `meta-llama/Llama-3.2-3B-Instruct` at revision
`0cb88a4f764b7a12671c53f0838cd831a0843b95`. The CPU sampler uses the Q4_K_M
GGUF converted from that snapshot with the project's llama.cpp revision
`8bb3cf0d216a5ae48360179f2931daf284be4d01`.

## Run

Extract the Lecture 27 `lab.zip` into `bonus_llama_3b/lab`, so its `env` and
`solutions` directories sit directly inside `lab`. You can also pass
`--lab /path/to/extracted/lab`. From the repository root, using the Python
environment with `transformers` and `psutil` installed, run:

```sh
python -B -m bonus_llama_3b.collect --threads 12
```

The output is `bonus_llama_3b/results/round0.jsonl`. The collector checks the
task count and replays 20 completions to verify behavior log-probabilities before
publishing the final file. `--pilot` runs the same checks on the first three
tasks and saves `results/pilot.jsonl`.

## Rebuild the model and sampler

Place the authorized Hugging Face snapshot in `bonus_llama_3b/models/hf` and
the pinned llama.cpp source in `bonus_llama_3b/llama.cpp`. Install the conversion
dependencies listed by llama.cpp. Run these commands from `bonus_llama_3b`:

```sh
cmake -S ../sampler -B build/sampler -DLLAMA_SOURCE="$PWD/llama.cpp" -DCMAKE_BUILD_TYPE=Release
cmake --build build/sampler --target ldls_sampler -j 8
cmake -S llama.cpp -B build/upstream -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF
cmake --build build/upstream --target llama-quantize -j 8
python ../scripts/prepare_model.py --hf models/hf --llama-source llama.cpp \
  --quantizer build/upstream/bin/llama-quantize \
  --output models/llama-3.2-3b-instruct-q4_k_m.gguf
```
