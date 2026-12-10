#!/usr/bin/env bash
#SBATCH --job-name=r2-precision
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --account=nsmext
#SBATCH --reservation=bhaskera
set -eo pipefail
group=/scratch/ldls-iiitd/ldls2026/group_4
source /scratch/ldls-iiitd/ldls2026/master/env.sh
cd "$group/round2-20261210"
deps="$group/super-succotash/.gpu-deps"
export PYTHONPATH="$PWD:$deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ ${1:-} == worker ]]; then
  test -n "$SLURM_JOB_ID"
  sha256sum -c "$2/checksums"
  python -u "$2/round2_precision.py" bf16
  python -u "$2/round2_precision.py" nf4
  exit 0
fi
sha256sum -c SHA256SUMS
sha256sum -c - <<'SUMS'
9b499dddeb3a94ac0d50c072db8fdbab6d8d171ea5d6eafdb7e25923c81bd13f  results/round2-group-scores.json
d8a9d0561fd1ec2b678c4039854213ffdf4ca3559a06f2d729f83351aa1ffdf6  results/round2-pair-scores.json
SUMS
out=$(mktemp -d "$PWD/precision-XXXXXXXX")
cp "$group/round2_precision.py" "$out/"
sha256sum "$out/round2_precision.py" > "$out/checksums"
python "$out/round2_precision.py" smoke | tee "$out/smoke.log"
args=(--output="$out/slurm-%j.out" "$group/round2_precision.sbatch" worker "$out")
sbatch --test-only "${args[@]}"
raw=$(sbatch --parsable "${args[@]}")
job=${raw%%;*}
echo "$job" | tee "$out/job.id"
echo "Results in $out"
while squeue -h -j "$job" -o '%T' | grep -q .; do sleep 10; done
sacct -X -j "$job" --format=JobID,State,ExitCode,Elapsed,AllocTRES | tee "$out/accounting.txt"
cat "$out/slurm-$job.out"
