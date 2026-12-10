# Pre-GPU walkthrough

The llama.cpp process consumes one request per line. Python renders the campus task,
passes the messages to llama.cpp, scores each completion with the Lecture 27
verifier, and writes a rollout row. The course calibration and pair mining tools
read the same row. Training reads the original IDs and uses the preceding
position's logits for every completion token, including a sampled stop token.

## Inputs and build

Extract the course `lab.zip` into this repository so that `lab/env` and
`lab/solutions` exist. Run the commands from the repository root unless noted.
The sampler and model preparation target llama.cpp revision
`8bb3cf0d216a5ae48360179f2931daf284be4d01`, the Project 0 revision.

```sh
cmake -S sampler -B build -DLLAMA_SOURCE=/absolute/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 4
(cd lab && python tools/test_verifier.py --env solutions/sql_env.py)
```

Use a local Hugging Face snapshot of the exact Llama-3.2-1B-Instruct revision
used for training. Build `llama-quantize` in a separate llama.cpp CLI build with
tools enabled. Install that checkout's GGUF conversion dependencies.

```sh
python scripts/prepare_model.py --hf /path/to/snapshot --llama-source /path/to/llama.cpp \
  --quantizer /path/to/llama-quantize --output models/round0-q4_k_m.gguf
python -m sampler.rollouts --sampler ./build/ldls_sampler --model models/round0-q4_k_m.gguf \
  collect --hf-tokenizer /path/to/snapshot --limit 3 --output results/pilot.jsonl
python scripts/check_prompt.py --hf /path/to/snapshot --rollouts results/pilot.jsonl
python -m sampler.rollouts --sampler ./build/ldls_sampler --model models/round0-q4_k_m.gguf \
  check results/pilot.jsonl
```

On Windows use the executable produced by the selected generator. The rollout
file records the exact messages, prompt and completion IDs, sampled
log-probabilities, per-task seed, model checksum, rewards, and timings.
Temperature is 1 and sampling uses the full softmax. Install
`requirements-cpu.txt` for RSS measurements and training checks. C1 forces
the saved IDs through llama.cpp in original batch order, following the same
prefix cache reuse and batch shapes as generation. Replaying the completions
one at a time changes the CPU kernel shapes and can change the logits.

## Benchmark and round 0

Run `collect` three times on the same tasks, with matching model, seed,
thread count and token budget. Use `--mode naive`, the default shared mode,
then shared mode with `--anchors configs/schema_anchors.json`. Summarize the
files with `python -m benchmarks.summarize NAIVE SHARED PRUNED`. The schema
anchors are a question-only heuristic. Compare verifier reward and active KV
with full prompts before selecting a training configuration. Run the timing
sweep in performance mode on AC power and pin to performance cores on hybrid
Intel hosts. Record the hardware and STREAM data from Project 1. On the same machine and
thread configuration, pass its measured STREAM bandwidth and the GGUF file
size in bytes as `--bandwidth-gbps` and `--weight-bytes`. The weights-only
roofline uses one weight read per decode step as an approximation. It excludes
compute, KV traffic and sampling overhead.

After the pilot, collect the training split without a limit for round 0.
Use the supplied calibration and pair mining scripts from inside `lab/`.

```sh
python tools/calibrate.py --env solutions/sql_env.py --rollouts ../results/round0.jsonl --split train
python tools/mine_pairs.py --env solutions/sql_env.py --rollouts ../results/round0.jsonl --split train --out ../results/pairs0.jsonl
```

If more than about 60% of groups have uniform rewards, revisit task tiers or
use a shared few-shot block and regenerate. Keep held-out tasks out of those decisions.
For a matched calibration pilot, add `--few-shot configs/campus_few_shot.md`
to `collect`. Use the same base model, training task IDs, per-task seeds, and
eight completions per task as the zero-shot pilot. Compare the uniform group
fraction, mean reward, and available preference pairs. The examples are shared
across prompts, and the rollout records their checksum and the actual messages.

## Correctness checks

| Check | Entry point |
| --- | --- |
| C1 behavior log-probabilities | Run the sampler `check` command above with the original sampler, GGUF, context, thread count and adapter, if used. |
| C2 toy bandit and C4 on-policy gradient | Run `python -m unittest tests.test_losses`. |
| C3 DPO reference | Install `requirements-reference.txt` in a CPU environment and run `python -m tests.check_trl`. |
| C5 adapter round trip | Follow [adapter conversion and C5](experiments.md#adapter-conversion-and-c5) with the original DPO adapter. See the [measured outcome](SUBMISSION_CLOSEOUT.md#assignment-check). |

## Training smoke tests

```sh
python -m unittest discover -s tests
python -m tests.check_trl
python -m training.train --smoke --objective dpo
python -m training.train --smoke --objective corrected
python -m training.train --smoke --objective naive
```

The TRL comparison uses `requirements-reference.txt` in a CPU environment.
The three smoke tests run the same objective and backpropagation paths on a
tiny model. The GPU entry point takes a Bhaskera YAML and rollout JSONL, and
takes a mined pairs JSONL for DPO. It caches teacher-forced log-probabilities
before the optimizer loop and writes the PEFT adapter on completion. Use
separate output paths for each objective.


Use `configs/bhaskera.yaml` as a starting point and set its model directory
to the exact snapshot used by `scripts/prepare_model.py`. After verification,
an example submission for corrected policy gradient is:

```sh
sbatch --account="$ACCOUNT" --reservation="$RESERVATION" slurm/train.sbatch \
  --objective corrected --config configs/bhaskera.yaml \
  --rollouts results/round0.jsonl --output results/corrected-r1
```

Use the current course allocation details when submitting. DPO additionally
requires `--pairs results/pairs0.jsonl`. Record each allocation in
`gpu_budget.csv`.
