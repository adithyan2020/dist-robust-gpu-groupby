from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from coevolution.distributions import (
    DistributionSpec,
    default_adversarial_suite,
    extract_distribution_sketch,
    generate_workload,
)
from coevolution.kernel_mutator import KernelCandidate, LLMKernelMutator


@dataclass
class CoEvolutionReport:
    rounds: int
    kernels: List[KernelCandidate]
    distributions: List[DistributionSpec]
    latency_matrix: np.ndarray  # shape: (num_kernels, num_distributions)
    regret_matrix: np.ndarray   # ratio latency / best_on_distribution
    minimax_kernel_id: str
    minimax_worst_regret: float
    portfolio_worst_regret: float


class AdversarialCoEvolutionEngine:
    """
    Minimax adversarial co-evolution loop:
      - Evaluates every verified GPU kernel candidate across the adversarial suite.
      - Identifies the distribution inducing highest latency regret.
      - Prompts the LLM mutator to evolve targeted kernels and adds verified improvements.
    """

    def __init__(self, mutator: LLMKernelMutator | None = None) -> None:
        self.mutator = mutator or LLMKernelMutator()

    def run(self, rounds: int = 3, num_rows: int = 20000) -> CoEvolutionReport:
        kernels = self.mutator.seed_population()
        distributions = default_adversarial_suite()
        workloads = [generate_workload(d, num_rows=num_rows) for d in distributions]
        sketches = [extract_distribution_sketch(k) for k, _ in workloads]

        for r in range(1, rounds + 1):
            lat_mat, reg_mat = self._evaluate_matrix(kernels, workloads)
            # Find kernel with lowest worst-case regret and its hardest adversarial distribution
            worst_regrets = reg_mat.max(axis=1)
            best_k_idx = int(np.argmin(worst_regrets))
            hardest_d_idx = int(np.argmax(reg_mat[best_k_idx]))

            mutated = self.mutator.mutate(kernels[best_k_idx], sketches[hardest_d_idx], generation=r)
            if all(k.kernel_id != mutated.kernel_id for k in kernels):
                exact, _ = self.mutator.execute_and_verify(mutated, *workloads[hardest_d_idx])
                if exact:
                    kernels.append(mutated)

            # Adversary spawns a harder skewed variant targeting current weaknesses
            adv_spec = DistributionSpec(
                name=f"evolved_adv_r{r}",
                family="heavy_hitter" if r % 2 == 1 else "hash_collision",
                cardinality=4096 * (r + 1),
                skew_param=min(0.92, 0.72 + 0.06 * r),
                stride=128 * r,
                seed=100 + r,
            )
            distributions.append(adv_spec)
            w = generate_workload(adv_spec, num_rows=num_rows)
            workloads.append(w)
            sketches.append(extract_distribution_sketch(w[0]))

        lat_mat, reg_mat = self._evaluate_matrix(kernels, workloads)
        worst_per_kernel = reg_mat.max(axis=1)
        best_single_idx = int(np.argmin(worst_per_kernel))

        # Oracle portfolio picks best kernel per distribution (upper bound for ML dispatcher)
        portfolio_best = lat_mat.min(axis=0)
        portfolio_worst_regret = float(np.max(portfolio_best / np.clip(portfolio_best, 1e-9, None)))

        return CoEvolutionReport(
            rounds=rounds,
            kernels=kernels,
            distributions=distributions,
            latency_matrix=lat_mat,
            regret_matrix=reg_mat,
            minimax_kernel_id=kernels[best_single_idx].kernel_id,
            minimax_worst_regret=round(float(worst_per_kernel[best_single_idx]), 4),
            portfolio_worst_regret=round(portfolio_worst_regret, 4),
        )

    def _evaluate_matrix(
        self, kernels: List[KernelCandidate], workloads: List[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[np.ndarray, np.ndarray]:
        lat = np.zeros((len(kernels), len(workloads)), dtype=np.float64)
        for i, k in enumerate(kernels):
            for j, (keys, vals) in enumerate(workloads):
                exact, ms = self.mutator.execute_and_verify(k, keys, vals)
                if not exact:
                    raise RuntimeError(f"Oracle mismatch detected for kernel {k.kernel_id}")
                lat[i, j] = ms
        best_per_dist = np.clip(lat.min(axis=0, keepdims=True), 1e-9, None)
        regret = lat / best_per_dist
        return lat, regret
