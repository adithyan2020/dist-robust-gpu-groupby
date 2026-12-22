<div align="center">

# Distribution-Robust GPU Group-By via Adversarial Co-Evolution

**LLM-Driven CUDA/LLVM Kernel Co-Evolution, Zero-Sum Nash Solver, Bit-Exact C++17 CPU Oracle, and Regret-Aware ML Runtime Dispatch on SLURM Clusters**

[![CUDA C++17](https://img.shields.io/badge/CUDA-6%20Kernel%20Families-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](kernels/src)
[![LLVM Pass](https://img.shields.io/badge/LLVM-New%20PM%20IR%20Pass-262D3A?style=for-the-badge&logo=llvm&logoColor=white)](llvm_pass/GroupByKernelAnalysisPass.cpp)
[![C++17 Oracle](https://img.shields.io/badge/C%2B%2B17-Bit--Exact%20Oracle-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)](kernels/cpu_oracle/cpu_oracle.cpp)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](src/coevolution)
[![SLURM](https://img.shields.io/badge/SLURM-Cluster%20Ready-0EA5E9?style=for-the-badge)](slurm/run_coevolution.sbatch)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

*Eliminating catastrophic GPU hash-aggregation tail latency under adversarial skew and hash collisions through minimax co-evolution, static LLVM IR diagnostics, bit-exact oracle gating, and sub-millisecond ML dispatch.*

</div>

---

## Overview

GPU hash aggregation (`GROUP BY`) exhibits extreme sensitivity to input key distributions. A global open-addressing hash table streams near peak HBM bandwidth on uniform high-cardinality keys, yet slows down by **10x to 40x** under Zipfian heavy-hitter atomic storms, crafted power-of-two stride collision attacks, or shared-memory spill cliffs.

This research framework formulates GPU kernel specialization as a **two-player minimax adversarial co-evolution game**:

1. **Adversarial Workload Evolver (9 Distribution Families):** Continuously mutates key distributions (Uniform, Zipfian, Heavy-Hitter, Stride Hash-Collision, Bitmask Collision, Clustered Runs, Bimodal, Sawtooth Periodic, and Non-Stationary Shifting) to expose worst-case latency regret across the kernel archive.
2. **LLVM/CUDA LLM Kernel Mutator (6 Kernel Families):** Inspects static LLVM IR diagnostics (global vs. shared atomic counts, loop depth, branch divergence, warp shuffle intrinsics) to evolve specialized CUDA C++ kernels and launch configurations.
3. **Zero-Tolerance C++17 Bit-Exact CPU Oracle:** Verifies every candidate kernel bit-for-bit on 64-bit `SUM`, `COUNT`, `MIN`, `MAX`, and Neumaier-compensated `float64` sums via a compiled C++17 shared library (`ctypes` ABI).
4. **Regret-Aware ML Runtime Dispatcher:** Extracts a 12-feature $O(1)$ sample distribution sketch in under 1 ms to select the optimal evolved kernel, with automatic out-of-distribution (OOD) fallback to the minimax-safe kernel.

---

## System Architecture

```text
+-------------------------------------------------------------------------------+
|               Minimax Adversarial Co-Evolution Loop (SLURM GPU)               |
|                                                                               |
|  +----------------------------------+     +--------------------------------+  |
|  | Adversarial Distribution Evolver |---->|   Payoff & Regret Matrix R     |  |
|  | (9 Families: Zipf, Heavy-Hitter, |     |   Fictitious-Play Nash Solver  |  |
|  |  Stride/Bitmask Collisions, etc.)|     |   & Pareto Frontier Pruning    |  |
|  +----------------+-----------------+     +----------------+---------------+  |
|                   ^                                        |                  |
|                   | Nash Worst-Regret Signal               v                  |
|  +----------------+-----------------+     +--------------------------------+  |
|  | LLM CUDA/LLVM Kernel Mutator     |<----|   Bit-Exact C++17 CPU Oracle   |  |
|  | + LLVM GroupByKernelAnalysisPass |     |   (SUM, COUNT, MIN, MAX, f64)  |  |
|  +----------------------------------+     +----------------+---------------+  |
+------------------------------------------------------------+------------------+
                                                             | Verified Archive
                                                             v
           +----------------------------------------------------------+
           |       Regret-Aware ML Runtime Dispatcher (< 1 ms)        |
           |  12-Feature O(1) Sketch -> RF/ExtraTrees/GBDT Selector   |
           |  Low Confidence (OOD) -> Safe Minimax Kernel Fallback    |
           +----------------------------------------------------------+
```

For mathematical derivations and algorithm details, see [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

---

## Six CUDA C++ Group-By Kernel Families

| Kernel Family | Source File | Primary Strength | Adversarial Failure Mode |
| :--- | :--- | :--- | :--- |
| **Global Open-Addressing Hash** | `kernels/src/global_hash_groupby.cu` | Uniform high-cardinality scans | Heavy-hitter atomic serialization & stride collisions |
| **Warp-Aggregated Hash** | `kernels/src/warp_agg_hash_groupby.cu` | Collapses duplicate keys via `__match_any_sync` | Extreme global skew across thousands of warps |
| **Shared-Memory Privatized Hash** | `kernels/src/shared_privatized_groupby.cu` | Low/medium cardinality & skewed tables | High cardinality spilling past SRAM slots |
| **Warp Bitonic Sort + Reduce** | `kernels/src/warp_sort_reduce_groupby.cu` | Immune to hash-collision attacks & clustered runs | Extra bitonic compare-exchange steps on random keys |
| **Two-Tier Heavy-Hitter Hybrid** | `kernels/src/heavy_hitter_hybrid_groupby.cu` | Register-resident top-K bypass + cold hash tail | Minor register comparison cost on uniform data |
| **Cache-Conscious Radix Partitioned** | `kernels/src/partitioned_radix_groupby.cu` | L2-resident per-partition shared aggregation | Two-pass scatter overhead on small cardinalities |

---

## Experimental Highlights (NVIDIA A100 Profile, 11 Adversarial Regimes)

Measured by `scripts/ablation_study.py` comparing static single-kernel baselines against the minimax evolved kernel and the regret-aware ML runtime dispatcher (lower latency regret is better; `1.000x` equals an omniscient per-query oracle):

| Dispatch Strategy | Mean Latency Regret | p95 Latency Regret | Worst-Case Regret |
| :--- | :---: | :---: | :---: |
| Static Global Hash (Fibonacci) | 12.713x | 48.816x | 81.423x |
| Static Global Hash (SplitMix64) | 3.950x | 12.457x | 16.286x |
| Static Shared-Memory Privatized | 4.848x | 11.389x | 13.032x |
| **Minimax Evolved Single Kernel** | **1.277x** | **1.420x** | **1.492x** |
| **ML Runtime Dispatcher + OOD Guard (Ours)** | **1.008x** | **1.046x** | **1.093x** |

---

## Project Structure

```text
dist-robust-gpu-groupby/
├── docs/
│   └── METHODOLOGY.md                         # Minimax game & dispatcher methodology
├── kernels/
│   ├── CMakeLists.txt                         # CUDA + C++17 build configuration
│   ├── include/groupby_common.h               # SplitMix64, Murmur3, 64-bit CAS atomics
│   ├── src/
│   │   ├── global_hash_groupby.cu             # Family 1: Global open-addressing hash
│   │   ├── warp_agg_hash_groupby.cu           # Family 2: __match_any_sync warp aggregation
│   │   ├── shared_privatized_groupby.cu       # Family 3: Block shared-memory privatization
│   │   ├── warp_sort_reduce_groupby.cu        # Family 4: Collision-immune warp bitonic sort
│   │   ├── heavy_hitter_hybrid_groupby.cu     # Family 5: Templated top-K register hybrid
│   │   └── partitioned_radix_groupby.cu       # Family 6: Two-pass radix partitioned hash
│   └── cpu_oracle/
│       ├── cpu_oracle.cpp                     # Bit-exact C++17 oracle (SUM/COUNT/MIN/MAX/f64)
│       └── oracle_selftest.cpp                # Standalone C++17 oracle verification binary
├── llvm_pass/
│   ├── CMakeLists.txt
│   └── GroupByKernelAnalysisPass.cpp          # LLVM New PM IR pass (atomics, loops, warp ops)
├── src/coevolution/
│   ├── config.py                              # GPU profiles (A100, H100, RTX 5070 Ti, L40S)
│   ├── distributions.py                       # 9 adversarial families + 12-feature O(1) sketch
│   ├── oracle.py                              # ctypes C++17 oracle bridge + mismatch diagnostics
│   ├── ir_analyzer.py                         # Static CUDA/IR diagnostics & safety validator
│   ├── hardware_model.py                      # Roofline + contention + spill GPU cost model
│   ├── nvrtc_runner.py                        # CuPy/NVRTC live GPU runner + CPU fallback
│   ├── kernel_mutator.py                      # LLM-guided CUDA synthesizer & mutator
│   ├── coevolution_loop.py                    # Fictitious-play Nash solver & Pareto frontier
│   └── dispatcher.py                          # Ensemble ML dispatcher + OOD minimax fallback
├── slurm/
│   ├── run_coevolution.sbatch                 # Single-GPU A100 SLURM job script
│   └── sweep_distributions.sbatch             # Multi-architecture SLURM array sweep
├── scripts/
│   ├── verify_cuda_kernels.py                 # Static analysis & safety check across all .cu files
│   ├── run_coevolution.py                     # CLI minimax co-evolution runner
│   ├── train_dispatcher.py                    # CLI model comparison & runtime dispatch eval
│   └── ablation_study.py                      # Static vs Minimax vs ML Dispatcher ablation table
├── tests/
│   ├── test_oracle.py
│   ├── test_distributions_and_ir.py
│   ├── test_coevolution_game.py
│   └── test_dispatcher_and_ablation.py
├── Makefile
└── .github/workflows/ci.yml
```

---

## Quick Start

### 1. Build the C++17 Bit-Exact CPU Oracle & Run Self-Test

```bash
make oracle
make selftest
```

### 2. Run Static CUDA Checks & All Unit Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make verify-cuda
make test
```

### 3. Run Minimax Co-Evolution, ML Dispatcher & Ablation Study

```bash
# Evolve kernels against adversarial distributions & solve Nash equilibrium
PYTHONPATH=src python3 scripts/run_coevolution.py --rounds 5 --num-rows 40000 --gpu-profile a100

# Train & compare RandomForest, ExtraTrees, and GradientBoosting dispatchers
PYTHONPATH=src python3 scripts/train_dispatcher.py --samples 144 --gpu-profile a100

# Reproduce the Static vs Minimax vs ML Dispatcher ablation table
PYTHONPATH=src python3 scripts/ablation_study.py --num-rows 25000 --gpu-profile a100
```

### 4. Submit on a SLURM GPU Cluster

```bash
sbatch slurm/run_coevolution.sbatch
```

---

## Citation

```bibtex
@inproceedings{raja2027distrobust,
  title     = {Distribution-Robust GPU Group-By via Adversarial Co-Evolution},
  author    = {Raja, Adithyan},
  year      = {2027},
  note      = {Manuscript targeting ICML / NeurIPS}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
