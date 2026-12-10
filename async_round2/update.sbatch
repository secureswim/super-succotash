#!/bin/bash
#SBATCH --job-name=ldls-async
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --output=slurm-async-%j.out

set -euo pipefail
python -m async_round2.trainer update "$@"
