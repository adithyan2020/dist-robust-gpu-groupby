<div align="center">

# Distribution-Robust GPU Group-By via Adversarial Co-Evolution

**LLM-Driven CUDA/LLVM Kernel Co-Evolution, Bit-Exact CPU Oracle Verification, and ML Runtime Dispatch on SLURM Clusters**

[![CUDA C++](https://img.shields.io/badge/CUDA-C%2B%2B17-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![LLVM Pass](https://img.shields.io/badge/LLVM-IR%20Analysis%20Pass-262D3A?style=for-the-badge&logo=llvm&logoColor=white)](https://llvm.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![SLURM Ready](https://img.shields.io/badge/SLURM-Cluster%20Jobs-0EA5E9?style=for-the-badge)](https://slurm.schedmd.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

*Evolving distribution-robust GPU hash and sort-based Group-By kernels against adversarial data skew via minimax co-evolution, verified bit-for-bit against a deterministic C++17 CPU oracle.*

</div>

---

## Overview

GPU hash-aggregation (`GROUP BY`) kernels exhibit extreme sensitivity to input key distributions. A global open-addressing hash table runs near peak HBM bandwidth on uniform high-cardinality keys, but collapses by **10x to 50x** under Zipfian heavy-hitter contention, crafted hash-collision strides, or bimodal skew.

This framework formulates GPU kernel specialization as a **minimax adversarial co-evolution game**:

1. **Adversarial Distribution Population ($\mathcal{D}$):** Evolves challenging key distributions (Zipfian skew, heavy-hitter spikes, stride hash-collision attacks, clustered runs, bimodal mixtures) that maximize the latency regret of existing kernels.
2. **LLM-Driven CUDA/LLVM Kernel Mutator ($\mathcal{K}$):** Uses LLVM IR static diagnostics (atomic density, warp branch divergence, memory coalescing ratio) to synthesize and mutate CUDA C++ Group-By kernels (global linear probing, shared-memory privatization, warp sort-reduce, and two-tier heavy-hitter hybrid tables).
3. **Bit-Exact C++17 CPU Oracle:** Every candidate kernel must pass deterministic bit-exact verification on counts and 64-bit/compensated sums before entering the archive.
4. **ML Runtime Dispatcher:** Extracts fast $O(1)$ sample distribution sketches (entropy, Gini coefficient, top-k mass, cardinality ratio, collision risk) at query time to dispatch the optimal evolved kernel and CUDA launch configuration.

---

## System Architecture

```text
+---------------------------------------------------------------------------+
|                   Minimax Adversarial Co-Evolution Loop                   |
|                                                                           |
|   +-------------------------------+     +-----------------------------+   |
|   | Adversarial Workload Evolver  |---->|  Evaluation Matrix (SLURM)  |   |
|   | (Uniform, Zipf, Heavy-Hitter, |     |  Latency Regret R(k, d)     |   |
|   |  Hash-Collision, Clustered)   |     +--------------+--------------+   |
|   +---------------+---------------+                    |                  |
|                   ^                                    v                  |
|                   | Max-Regret Feedback    +--------------------------+   |
|   +---------------+---------------+        |  Bit-Exact C++17 Oracle  |   |
|   | LLM CUDA/LLVM Kernel Mutator  |<-------+  (Zero-Tolerance Gate)   |   |
|   | + LLVM IR Analysis Pass       |        +------------+-------------+   |
|   +-------------------------------+                     |                 |
+---------------------------------------------------------+-----------------+
                                                          | Verified Archive
                                                          v
              +-------------------------------------------------------+
              |        ML Runtime Dispatcher (Sub-ms Overhead)        |
              |  Sample Sketch -> Classifier -> Optimal Kernel + Grid |
              +-------------------------------------------------------+
```

---

## Kernel Family Taxonomy

| Kernel Family | File | Best Regime | Failure Mode (Adversarial) |
| :--- | :--- | :--- | :--- |
| **Global Open-Addressing Hash** | `kernels/src/global_hash_groupby.cu` | High cardinality, uniform keys | Zipfian heavy-hitter atomic storms, stride collisions |
| **Shared-Memory Privatized Hash** | `kernels/src/shared_privatized_groupby.cu` | Low/medium cardinality, skewed keys | High cardinality exceeding SRAM table capacity |
| **Warp Sort-and-Reduce** | `kernels/src/warp_sort_reduce_groupby.cu` | Adversarial hash collisions, clustered runs | Extra log-factor sort passes on uniform data |
| **Two-Tier Heavy-Hitter Hybrid** | `kernels/src/heavy_hitter_hybrid_groupby.cu` | Bimodal / Zipfian skew with long tail | Minor overhead on purely uniform high-cardinality keys |

---

## Project Structure

```text
dist-robust-gpu-groupby/
├── kernels/
│   ├── CMakeLists.txt
│   ├── include/groupby_common.h               # Shared CUDA/C++ types, hashers, warp helpers
│   ├── src/
│   │   ├── global_hash_groupby.cu             # Global open-addressing hash Group-By
│   │   ├── shared_privatized_groupby.cu       # Block-local shared-memory privatized Group-By
│   │   ├── warp_sort_reduce_groupby.cu        # Collision-immune warp sort + run-length reduce
│   │   └── heavy_hitter_hybrid_groupby.cu     # Evolved two-tier heavy-hitter hybrid kernel
│   └── cpu_oracle/
│       └── cpu_oracle.cpp                     # Bit-exact C++17 reference oracle (C ABI)
├── llvm_pass/
│   ├── CMakeLists.txt
│   └── GroupByKernelAnalysisPass.cpp          # LLVM New PM IR pass (divergence/atomics/coalescing)
├── src/coevolution/
│   ├── distributions.py                       # Adversarial generators + O(1) distribution sketches
│   ├── oracle.py                              # ctypes C++17 oracle bridge + NumPy bit-exact verifier
│   ├── kernel_mutator.py                      # LLM-guided CUDA/LLVM mutator & prompt engine
│   ├── coevolution_loop.py                    # Minimax regret matrix & Pareto frontier selector
│   └── dispatcher.py                          # RandomForest/GBT ML runtime dispatcher
├── slurm/
│   ├── run_coevolution.sbatch                 # Multi-GPU SLURM co-evolution array job
│   └── sweep_distributions.sbatch             # Distribution parameter sweep job
├── scripts/
│   ├── run_benchmark.py                       # End-to-end co-evolution & oracle verification CLI
│   └── train_dispatcher.py                    # Train and evaluate the ML runtime dispatcher
├── tests/
│   └── test_coevolution.py
└── .github/workflows/ci.yml
```

---

## Quick Start

### 1. Build the Bit-Exact C++17 CPU Oracle (and CUDA Kernels on GPU nodes)

```bash
# Compile the standalone C++17 CPU oracle shared library
g++ -O3 -std=c++17 -shared -fPIC kernels/cpu_oracle/cpu_oracle.cpp -o kernels/cpu_oracle/libcpu_oracle.so

# Full CUDA + C++ CMake build (requires NVIDIA CUDA Toolkit)
cmake -S kernels -B build/kernels
cmake --build build/kernels -j
```

### 2. Run Co-Evolution, Oracle Verification, and ML Dispatcher Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 3. Run Benchmark & Train the Runtime Dispatcher

```bash
PYTHONPATH=src python3 scripts/run_benchmark.py --rounds 4 --num-rows 50000
PYTHONPATH=src python3 scripts/train_dispatcher.py --samples 180
```

### 4. Launch on a SLURM GPU Cluster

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
