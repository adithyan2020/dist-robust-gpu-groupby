#!/bin/bash
#SBATCH --job-name=groupby-dist-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-sweep-%A_%a.out

set -euo pipefail
mkdir -p logs artifacts
PROFILES=("a100" "h100" "rtx5070ti" "l40s")
PROFILE="${PROFILES[$SLURM_ARRAY_TASK_ID]}"

source .venv/bin/activate
export PYTHONPATH=src
python3 scripts/run_coevolution.py --rounds 5 --num-rows 250000 --gpu-profile "$PROFILE" --out "artifacts/coevo_${PROFILE}.json"
