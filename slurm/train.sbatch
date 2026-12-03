#!/bin/bash
#SBATCH --job-name=ldls-rl
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m training.train "$@"
