#!/bin/bash
# Submit one-GPU updates spaced from submission time. Run from the repo root.
set -eo pipefail

if [[ ${1:-} != [1-9]* || ${2:-} != [1-9]* || ${1:-} == *[!0-9]* || ${2:-} == *[!0-9]* ]]; then
    echo "Usage: bash async_round2/schedule.sh UPDATES INTERVAL_MINUTES [SBATCH_FLAGS...] -- UPDATE_FLAGS..." >&2
    exit 2
fi
updates=$1
interval=$2
shift 2
slurm_flags=()
while (( $# )) && [[ $1 != -- ]]; do
    slurm_flags+=("$1")
    shift
done
if (( $# < 2 )); then
    echo "Provide trainer arguments after --" >&2
    exit 2
fi
shift

job=""
for (( i=0; i<updates; i++ )); do
    dependency=()
    if (( i > 0 )); then
        dependency=(--dependency="afterok:$job" --kill-on-invalid-dep=yes --begin="now+$((i * interval))minutes")
    fi
    receipt=$(sbatch --parsable "${slurm_flags[@]}" "${dependency[@]}" async_round2/update.sbatch "$@")
    job=${receipt%%;*}
    printf '%s\n' "$job"
done
