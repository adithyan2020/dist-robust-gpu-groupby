#!/bin/bash
#SBATCH --job-name=gpu-groupby-coevo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-coevo-%j.out

set -euo pipefail
mkdir -p logs artifacts

module load cuda/12.4 || true
module load gcc/12.2 || true
module load python/3.11 || true

source .venv/bin/activate
g++ -O3 -std=c++17 -Wall -Wextra -shared -fPIC   kernels/cpu_oracle/cpu_oracle.cpp -o kernels/cpu_oracle/libcpu_oracle.so

export PYTHONPATH=src
python3 scripts/run_coevolution.py --rounds 8 --num-rows 500000 --gpu-profile a100 --out artifacts/coevo_a100.json
python3 scripts/train_dispatcher.py --samples 240 --gpu-profile a100 --out artifacts/dispatcher_a100.json
python3 scripts/ablation_study.py --num-rows 100000 --out artifacts/ablation_a100.json
