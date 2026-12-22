#!/bin/bash
#SBATCH --job-name=gpu-groupby-coevo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-coevo-%j.out

set -euo pipefail

module load cuda/12.4
module load gcc/12.2
module load python/3.11

source .venv/bin/activate
g++ -O3 -std=c++17 -shared -fPIC kernels/cpu_oracle/cpu_oracle.cpp -o kernels/cpu_oracle/libcpu_oracle.so

export PYTHONPATH=src
python3 scripts/run_benchmark.py --rounds 8 --num-rows 1000000
python3 scripts/train_dispatcher.py --samples 300
