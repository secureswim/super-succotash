# True asynchronous Round 2 B2

The laptops sample continuously. Each scheduled Slurm job takes a snapshot of
the completed shards, trains on up to its group budget, and publishes a new
adapter. The job accepts rollouts from any previously published policy and
exits immediately if the queue is empty. Each laptop checks for a newer
adapter between shards. Rollouts that finish during a GPU job can be used by
a later job.

## End-to-end pilot

The laptop uploaded four two-task shards, picked up the first GPU update's
adapter, and used it for new rollouts. The second update consumed four
groups from policy 0 and two groups from policy 1. The two updates consumed
eight groups in total. No shard overlapped a GPU optimizer window.

| Policy | Pass@1 | Pass@8 | Correct completions |
| --- | ---: | ---: | ---: |
| Starting policy 0 | 21.875% | 49.68% | 14/64 |
| Final policy 2 | 28.125% | 50.00% | 18/64 |

Both policies used four matched held-out tasks and two waves of eight
completions per task. Update 2 sequence ESS was 8.99% at lag 1 and 31.68%
at lag 0. These measurements describe this pilot. See the
[metrics, update inputs and artifact hashes](pilot-results.json).

## Before scheduling a GPU job

From the repository root, run the two-update CPU smoke test:

```sh
python -m unittest async_round2.test_async
```

Use the same selected Round 1 PEFT adapter and its C5-checked GGUF as the
Round 2 B2 baseline. The cluster uses the existing Bhaskera environment and
needs the matched HF base snapshot, the pinned llama.cpp converter, and its
conversion dependencies. Laptops need the existing CPU sampler, verifier,
GGUF base and HF tokenizer from the [pre-GPU walkthrough](../docs/pre-gpu.md).
The exchange holds immutable checkpoints and completed rollout shards. Use
one cluster path writable through the SSH endpoint used by the laptops.
Use a fresh exchange for each experiment.

### Initialize on the cluster

Set `EXCHANGE` to an absolute path visible from the Slurm compute nodes.
Set `BASE_SHA` to the SHA-256 of the laptops' base GGUF. Version 0 is the
selected Round 1 policy. Version -1 denotes archived base-policy rollouts.

```sh
python -m async_round2.trainer init --exchange "$EXCHANGE" \
  --adapter "$ROUND1_PEFT" --gguf "$ROUND1_GGUF" --base-sha256 "$BASE_SHA"

# Optional if you already have a matching starting batch.
python -m async_round2.trainer enqueue --exchange "$EXCHANGE" \
  --version -1 --limit 16 results/round0.jsonl
```

Use `--version 0` to import rollouts generated with the Round 1 adapter.
Import only training shards and match the baseline's prompt and generation
settings. If using a seed file, budget enough group slots across the jobs to
reach the shards the actors produce. The queue uses oldest completed shards
first and remembers its position if an update uses part of a shard.

### Start the laptops

Set `REMOTE_EXCHANGE` to `user@cluster:/absolute/cluster/exchange` and
`LOCAL_EXCHANGE` to a persistent local directory. Set `WORKER` to a distinct
zero-based index on each laptop and give every laptop the same total
`WORKERS`. Keep those settings, the shard size and the seed fixed when
resuming a worker.

```sh
python -m async_round2.actor --exchange "$LOCAL_EXCHANGE" --remote "$REMOTE_EXCHANGE" \
  --worker "$WORKER" --workers "$WORKERS" --tasks-per-shard 4 \
  --sampler ./build/ldls_sampler --model "$BASE_GGUF" --hf-tokenizer "$HF_BASE"
```

The actors exchange completed shards and GGUF adapters through SSH. Windows
uses native PowerShell OpenSSH and SCP. Linux uses rsync by default and can
select the same SCP transport with `--openssh`. With the SCP transport,
provide `--ssh-port` and `--ssh-identity` when your SSH configuration needs
them. Verify that the same host and key work with `ssh -o BatchMode=yes`
before leaving the run unattended. Match the baseline prompt date with
`--date-string` if needed. The actors can also
use a shared filesystem by using the cluster exchange directly and omitting
`--remote`. Each laptop works through its own slice of the training tasks
and keeps all eight completions per task. Match any extra `--few-shot`,
`--anchors`, sampler mode, or token limit used by the baseline. The default is
continuous collection. Use `--max-shards N` for a bounded actor or stop it
after the final update. Re-running a stopped actor against the same local
exchange resumes after its last complete shard and retries its upload.

### Schedule short GPU updates

Choose the interval from the time it takes the laptops to finish a shard.
For example, three updates with hourly earliest start times look like this:

```sh
bash async_round2/schedule.sh 3 60 --account="$ACCOUNT" --reservation="$RESERVATION" -- \
  --exchange "$EXCHANGE" --config configs/bhaskera-qlora.yaml \
  --converter "$LLAMA_SOURCE/convert_lora_to_gguf.py" --hf-base "$HF_BASE" --max-groups 16
```

This queues three independent allocations with successful completion
dependencies. SLURM can start them after their requested times. Set
`--time` on the scheduling command if you want a shorter limit than the
40-minute default, and account for BF16 scoring and GGUF conversion in the
allocation. Start the actor before the first job, either with a seed batch
or after a completed shard arrives. The job takes its snapshot at its actual
start time, and never waits for a batch sampled by the current checkpoint.
For a single retry or additional update, submit `async_round2/update.sbatch`
with the same trainer arguments. Use a single scheduler per exchange.

Each update runs a BF16 teacher-forced prepass with its starting checkpoint
and a fixed base reference, then applies the existing corrected B2 loss with
QLoRA. It resumes AdamW from the previous update. The adapter, optimizer,
rollout cursor and metrics are committed together only after GGUF conversion
succeeds. Count actual steps in the report to match the baseline's training
budget. Set `--epochs` or `--max-groups` to match the planned budget. Record
each Slurm allocation, including skips or failures, in `gpu_budget.csv`.

### Report and evaluate

```sh
python -m async_round2.trainer report --exchange "$EXCHANGE" > async-report.json
```

The report lists each batch's behavior version, the lag from the checkpoint
that scored it at the start of that update, and sequence-level ESS as a
fraction of the number of completions. It also pools ESS by lag within each
update and lists which shard collection windows overlapped GPU optimizer
windows. Use synchronized clocks on the laptops and the cluster for those
timestamps. Collection windows include sampler startup and verifier time.
A batch that overlaps an update and is used by a later one demonstrates
feedback across jobs. The report excludes archived seed files from overlap
checks since their collection timestamps are unavailable.

Evaluate the final `policies/<version>/adapter.gguf` on the same two
held-out waves as the baseline. Compare pass@1, pass@8, optimizer steps,
allocated GPU time, and ESS versus lag. See the
[held-out instructions](../docs/experiments.md#held-out-evaluation).
