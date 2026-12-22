#!/bin/bash
#SBATCH --job-name=groupby-dist-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-sweep-%A_%a.out

set -euo pipefail
source .venv/bin/activate
export PYTHONPATH=src
python3 scripts/run_benchmark.py --rounds 3 --num-rows 250000
