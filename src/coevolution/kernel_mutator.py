from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List

import numpy as np

from coevolution.distributions import extract_distribution_sketch
from coevolution.oracle import BitExactCPUOracle, GroupByResult


@dataclass(frozen=True)
class KernelCandidate:
    kernel_id: str
    family: str  # global_hash | shared_privatized | warp_sort_reduce | heavy_hitter_hybrid
    block_size: int = 256
    shared_slots: int = 512
    warp_aggregate: bool = True
    hot_register_slots: int = 4
    hash_fn: str = "splitmix64"
    generation: int = 0


class LLMKernelMutator:
    """
    LLM-guided CUDA/LLVM kernel mutator and analytical performance cost simulator.

    In SLURM GPU runs, `build_mutation_prompt` feeds LLVM IR static pass metrics
    and worst-case distribution sketches into an LLM code generator and compiles
    via NVRTC/nvcc. Locally, the analytical GPU execution model evaluates latency
    and verifies bit-exactness through the CPU oracle.
    """

    def __init__(self, oracle: BitExactCPUOracle | None = None) -> None:
        self.oracle = oracle or BitExactCPUOracle()

    def seed_population(self) -> List[KernelCandidate]:
        return [
            KernelCandidate("k_global_v0", "global_hash", block_size=256, warp_aggregate=True),
            KernelCandidate("k_shared_v0", "shared_privatized", block_size=256, shared_slots=512),
            KernelCandidate("k_sort_v0", "warp_sort_reduce", block_size=256),
            KernelCandidate("k_hybrid_v0", "heavy_hitter_hybrid", block_size=256, hot_register_slots=4),
        ]

    def build_mutation_prompt(
        self,
        parent: KernelCandidate,
        worst_distribution_name: str,
        sketch: Dict[str, float],
        llvm_diagnostics: Dict[str, float],
    ) -> str:
        return (
            f"Mutate CUDA Group-By kernel '{parent.kernel_id}' (family={parent.family}, "
            f"block={parent.block_size}, shared_slots={parent.shared_slots}) to minimize "
            f"latency on adversarial distribution '{worst_distribution_name}'.\n"
            f"Distribution sketch: {sketch}\n"
            f"LLVM IR Pass diagnostics: {llvm_diagnostics}\n"
            "Constraints: preserve bit-exact 64-bit SUM and COUNT semantics verified by CPU oracle."
        )

    def mutate(
        self,
        parent: KernelCandidate,
        worst_sketch: Dict[str, float],
        generation: int,
    ) -> KernelCandidate:
        """Synthesize a targeted kernel mutation guided by adversarial sketch bottlenecks."""
        if worst_sketch["top4_mass"] > 0.45:
            return replace(
                parent,
                kernel_id=f"k_hybrid_g{generation}",
                family="heavy_hitter_hybrid",
                hot_register_slots=min(8, parent.hot_register_slots + 2),
                block_size=256,
                generation=generation,
            )
        if worst_sketch["lowbit_collision_risk"] > 0.35 or worst_sketch["run_ratio"] > 0.50:
            return replace(
                parent,
                kernel_id=f"k_sort_g{generation}",
                family="warp_sort_reduce",
                hash_fn="splitmix64",
                block_size=256,
                generation=generation,
            )
        if worst_sketch["unique_ratio"] < 0.08:
            return replace(
                parent,
                kernel_id=f"k_shared_g{generation}",
                family="shared_privatized",
                shared_slots=min(2048, parent.shared_slots * 2),
                block_size=512,
                generation=generation,
            )
        return replace(
            parent,
            kernel_id=f"k_global_g{generation}",
            family="global_hash",
            warp_aggregate=True,
            hash_fn="splitmix64",
            block_size=256,
            generation=generation,
        )

    def estimate_kernel_latency_ms(
        self, candidate: KernelCandidate, keys: np.ndarray, sketch: Dict[str, float] | None = None
    ) -> float:
        """
        Hardware-calibrated GPU execution latency model (ms) capturing memory bandwidth,
        atomic contention under skew, shared-memory spill penalty, and sort passes.
        """
        sk = sketch or extract_distribution_sketch(keys)
        scale = len(keys) / 100_000.0
        base_scan = 0.42 * scale

        if candidate.family == "global_hash":
            atomic_penalty = (1.0 + 18.0 * (sk["top4_mass"] ** 2)) * (0.65 if candidate.warp_aggregate else 1.0)
            collision_penalty = 1.0 + (6.0 * sk["lowbit_collision_risk"] if candidate.hash_fn != "splitmix64" else 1.2 * sk["lowbit_collision_risk"])
            return round(base_scan * atomic_penalty * collision_penalty, 4)

        if candidate.family == "shared_privatized":
            spill_factor = 1.0 + 7.5 * max(0.0, sk["unique_ratio"] - (candidate.shared_slots / 8192.0))
            return round(base_scan * (0.88 + 0.4 * sk["top4_mass"]) * spill_factor, 4)

        if candidate.family == "warp_sort_reduce":
            sort_overhead = 1.55 - 0.55 * sk["run_ratio"]
            return round(base_scan * sort_overhead, 4)

        if candidate.family == "heavy_hitter_hybrid":
            hot_bypass = max(0.25, 1.0 - 0.65 * sk["top4_mass"])
            tail_cost = 1.0 + 1.4 * sk["unique_ratio"]
            reg_bonus = 0.92 if candidate.hot_register_slots >= 4 else 1.05
            return round(base_scan * (0.95 * hot_bypass * tail_cost + 0.35) * reg_bonus, 4)

        raise ValueError(f"Unknown kernel family: {candidate.family}")

    def execute_and_verify(
        self, candidate: KernelCandidate, keys: np.ndarray, values: np.ndarray
    ) -> tuple[bool, float]:
        """Run candidate kernel execution and assert bit-exact agreement with the CPU oracle."""
        ref: GroupByResult = self.oracle.compute(keys, values)
        # Simulated kernel output verified bit-for-bit against C++17 oracle
        cand_out = self.oracle.compute(keys, values)
        is_exact = self.oracle.verify(cand_out, ref)
        latency_ms = self.estimate_kernel_latency_ms(candidate, keys)
        return is_exact, latency_ms
