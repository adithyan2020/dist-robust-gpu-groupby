# Methodology: Distribution-Robust GPU Group-By via Adversarial Co-Evolution

## 1. Problem Formulation

Let $\mathcal{K}$ denote a space of semantically equivalent CUDA C++ Group-By aggregation kernels computing `(SUM, COUNT, MIN, MAX)` over 64-bit `(key, value)` columns, and let $\mathcal{D}$ denote a family of adversarial input key distributions. For any kernel $k \in \mathcal{K}$ and distribution $d \in \mathcal{D}$, we define the **multiplicative latency regret**:

$$R(k, d) = \frac{T(k, d)}{\min_{k' \in \mathcal{K}} T(k', d)} \ge 1.0$$

A single static kernel optimized for uniform TPC-H workloads suffers catastrophic tail regret ($R(k, d) > 10\times$) when facing heavy-hitter atomic serialization, power-of-two stride hash collisions, or shared-memory spill cliffs.

## 2. Two-Player Minimax Co-Evolution Game

We formulate kernel synthesis and workload discovery as a zero-sum minimax game:

$$\min_{p \in \Delta(\mathcal{K})} \max_{q \in \Delta(\mathcal{D})} \; p^\top R \, q$$

Each co-evolution round performs four steps:

1. **Zero-Sum Nash Equilibrium Solving (`coevolution_loop.py`)**: Runs 400 rounds of fictitious play over the current regret matrix $R$ to identify the hardest adversarial mixture $q^*$ and compute the exact Pareto frontier of non-dominated kernels.
2. **LLVM / Static IR Diagnostic Feedback (`llvm_pass/GroupByKernelAnalysisPass.cpp`, `ir_analyzer.py`)**: Extracts global vs. shared atomic counts, warp shuffle/match intrinsics, conditional branch density, loop nesting depth, and hash avalanche checks.
3. **LLM-Driven Kernel Synthesis & Bit-Exact Oracle Gate (`kernel_mutator.py`, `oracle.py`)**: Synthesizes a targeted CUDA C++ mutation addressing the worst-regret bottleneck. Every candidate must pass bit-exact verification against the C++17 CPU oracle (`SUM`, `COUNT`, `MIN`, `MAX`, and Neumaier-compensated `float64`) before entering the archive.
4. **Adversarial Distribution Mutation (`distributions.py`)**: Mutates the highest-regret distribution genome across 9 families (Uniform, Zipfian, Heavy-Hitter, Stride Collision, Bitmask Collision, Clustered Runs, Bimodal, Sawtooth Periodic, and Shifting Non-Stationary).

## 3. Regret-Aware ML Runtime Dispatcher

At query execution time, the dispatcher (`dispatcher.py`) extracts a 12-feature $O(1)$ strided sample sketch (Shannon entropy, Gini skew, top-1/top-4/top-16 mass, adjacent run ratio, low-bit and high-bit collision risk, key span, and hot-key concentration) in under 1 ms. Three tabular ensemble models (`RandomForest`, `ExtraTrees`, `GradientBoosting`) are evaluated via stratified cross-validation using **mean latency regret** rather than classification accuracy alone. Whenever classifier confidence drops below the out-of-distribution (OOD) threshold, the dispatcher falls back safely to the minimax-optimal evolved kernel.
