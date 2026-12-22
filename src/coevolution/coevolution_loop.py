from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from coevolution.config import CoEvolutionConfig
from coevolution.distributions import (
    DistributionSpec,
    default_adversarial_suite,
    extract_distribution_sketch,
    generate_workload,
    mutate_adversarial_distribution,
)
from coevolution.hardware_model import GPUGroupByCostModel, KernelCandidate
from coevolution.kernel_mutator import LLMKernelMutator


@dataclass
class RoundTelemetry:
    round_num: int
    num_kernels: int
    num_distributions: int
    minimax_kernel_id: str
    minimax_worst_regret: float
    nash_value_regret: float
    pareto_frontier_size: int
    added_kernel_id: str | None
    added_distribution_name: str | None


@dataclass
class CoEvolutionReport:
    gpu_profile: str
    rounds: int
    kernels: List[KernelCandidate]
    distributions: List[DistributionSpec]
    latency_matrix: np.ndarray
    regret_matrix: np.ndarray
    pareto_kernel_ids: List[str]
    minimax_kernel_id: str
    minimax_worst_regret: float
    nash_kernel_weights: Dict[str, float]
    nash_distribution_weights: Dict[str, float]
    nash_expected_regret: float
    history: List[RoundTelemetry]

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "gpu_profile": self.gpu_profile,
            "rounds": self.rounds,
            "num_kernels": len(self.kernels),
            "num_distributions": len(self.distributions),
            "minimax_kernel_id": self.minimax_kernel_id,
            "minimax_worst_regret": self.minimax_worst_regret,
            "nash_expected_regret": self.nash_expected_regret,
            "pareto_kernel_ids": self.pareto_kernel_ids,
            "nash_kernel_weights": self.nash_kernel_weights,
            "nash_distribution_weights": self.nash_distribution_weights,
            "history": [
                {
                    "round": h.round_num,
                    "minimax_kernel": h.minimax_kernel_id,
                    "minimax_worst_regret": h.minimax_worst_regret,
                    "nash_value_regret": h.nash_value_regret,
                    "pareto_size": h.pareto_frontier_size,
                    "added_kernel": h.added_kernel_id,
                    "added_distribution": h.added_distribution_name,
                }
                for h in self.history
            ],
        }

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_summary_dict(), indent=2), encoding="utf-8")


def solve_zero_sum_nash_fictitious_play(
    regret_matrix: np.ndarray, iterations: int = 400
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Approximate the mixed-strategy Nash equilibrium of the zero-sum regret game:
      min_{p in Delta(K)} max_{q in Delta(D)} p^T R q
    where Kernel player chooses p to minimize regret and Adversary chooses q to maximize regret.
    """
    num_k, num_d = regret_matrix.shape
    k_counts = np.zeros(num_k, dtype=np.float64)
    d_counts = np.zeros(num_d, dtype=np.float64)

    k_idx = int(np.argmin(regret_matrix.max(axis=1)))
    d_idx = int(np.argmax(regret_matrix[k_idx]))
    k_counts[k_idx] += 1.0
    d_counts[d_idx] += 1.0

    for t in range(1, iterations + 1):
        d_mix = d_counts / float(t)
        expected_k_regret = regret_matrix @ d_mix
        best_k = int(np.argmin(expected_k_regret))

        k_mix = k_counts / float(t)
        expected_d_regret = k_mix @ regret_matrix
        best_d = int(np.argmax(expected_d_regret))

        k_counts[best_k] += 1.0
        d_counts[best_d] += 1.0

    p = k_counts / k_counts.sum()
    q = d_counts / d_counts.sum()
    game_val = float(p @ regret_matrix @ q)
    return p, q, round(game_val, 4)


def compute_pareto_frontier(regret_matrix: np.ndarray) -> List[int]:
    """Return indices of non-dominated kernels (Pareto optimal across all distributions)."""
    num_k = regret_matrix.shape[0]
    frontier: List[int] = []
    for i in range(num_k):
        dominated = False
        for j in range(num_k):
            if i == j:
                continue
            if np.all(regret_matrix[j] <= regret_matrix[i] + 1e-9) and np.any(
                regret_matrix[j] < regret_matrix[i] - 1e-9
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    return frontier


class AdversarialCoEvolutionEngine:
    """
    Minimax adversarial co-evolution engine pitting a population of CUDA Group-By
    kernels against a co-evolving population of adversarial key distributions.
    """

    def __init__(
        self,
        mutator: LLMKernelMutator | None = None,
        cfg: CoEvolutionConfig | None = None,
    ) -> None:
        self.cfg = cfg or CoEvolutionConfig()
        self.mutator = mutator or LLMKernelMutator(
            cost_model=GPUGroupByCostModel(self.cfg.gpu_profile)
        )

    def _evaluate_matrix(
        self, kernels: List[KernelCandidate], workloads: List[Tuple[np.ndarray, np.ndarray]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        lat = np.zeros((len(kernels), len(workloads)), dtype=np.float64)
        for i, k in enumerate(kernels):
            for j, (keys, vals) in enumerate(workloads):
                exact, ms, _ = self.mutator.evaluate_candidate(k, keys, vals)
                if not exact:
                    raise RuntimeError(f"Bit-exact oracle check failed for {k.kernel_id}")
                lat[i, j] = ms
        best_per_dist = np.clip(lat.min(axis=0, keepdims=True), 1e-9, None)
        regret = lat / best_per_dist
        return lat, regret

    def run(
        self, rounds: int | None = None, num_rows: int | None = None
    ) -> CoEvolutionReport:
        total_rounds = rounds if rounds is not None else self.cfg.rounds
        rows = num_rows if num_rows is not None else self.cfg.num_rows
        rng = np.random.default_rng(self.cfg.seed)

        kernels = self.mutator.seed_population()
        distributions = default_adversarial_suite()
        workloads = [generate_workload(d, num_rows=rows) for d in distributions]
        sketches = [extract_distribution_sketch(k) for k, _ in workloads]
        history: List[RoundTelemetry] = []

        for r in range(1, total_rounds + 1):
            lat_mat, reg_mat = self._evaluate_matrix(kernels, workloads)
            p_mix, q_mix, game_val = solve_zero_sum_nash_fictitious_play(
                reg_mat, iterations=self.cfg.nash_iterations
            )
            pareto_idx = compute_pareto_frontier(reg_mat)

            worst_per_kernel = reg_mat.max(axis=1)
            best_k_idx = int(np.argmin(worst_per_kernel))
            # Pick the distribution weighted highest by the Nash adversary
            hardest_d_idx = int(np.argmax(q_mix))

            # 1. Kernel Player mutates to defeat the hardest Nash adversarial distribution
            mutated_k = self.mutator.mutate(
                parent=kernels[best_k_idx],
                worst_dist_name=distributions[hardest_d_idx].name,
                worst_sketch=sketches[hardest_d_idx],
                generation=r,
            )
            added_k: str | None = None
            if all(k.kernel_id != mutated_k.kernel_id for k in kernels):
                exact, _, _ = self.mutator.evaluate_candidate(mutated_k, *workloads[hardest_d_idx])
                if exact and len(kernels) < self.cfg.max_archive_size:
                    kernels.append(mutated_k)
                    added_k = mutated_k.kernel_id

            # 2. Adversary mutates its highest-regret distribution to stress the kernel archive
            adv_parent = distributions[hardest_d_idx]
            new_dist = mutate_adversarial_distribution(adv_parent, generation=r, rng=rng)
            new_workload = generate_workload(new_dist, num_rows=rows)
            distributions.append(new_dist)
            workloads.append(new_workload)
            sketches.append(extract_distribution_sketch(new_workload[0]))

            history.append(
                RoundTelemetry(
                    round_num=r,
                    num_kernels=len(kernels),
                    num_distributions=len(distributions),
                    minimax_kernel_id=kernels[best_k_idx].kernel_id,
                    minimax_worst_regret=round(float(worst_per_kernel[best_k_idx]), 4),
                    nash_value_regret=game_val,
                    pareto_frontier_size=len(pareto_idx),
                    added_kernel_id=added_k,
                    added_distribution_name=new_dist.name,
                )
            )

        lat_mat, reg_mat = self._evaluate_matrix(kernels, workloads)
        p_mix, q_mix, game_val = solve_zero_sum_nash_fictitious_play(
            reg_mat, iterations=self.cfg.nash_iterations
        )
        pareto_idx = compute_pareto_frontier(reg_mat)
        worst_per_kernel = reg_mat.max(axis=1)
        best_single_idx = int(np.argmin(worst_per_kernel))

        nash_k_weights = {
            kernels[i].kernel_id: round(float(p_mix[i]), 4)
            for i in range(len(kernels))
            if p_mix[i] >= 0.01
        }
        nash_d_weights = {
            distributions[j].name: round(float(q_mix[j]), 4)
            for j in range(len(distributions))
            if q_mix[j] >= 0.01
        }

        return CoEvolutionReport(
            gpu_profile=self.mutator.cost_model.profile.name,
            rounds=total_rounds,
            kernels=kernels,
            distributions=distributions,
            latency_matrix=lat_mat,
            regret_matrix=reg_mat,
            pareto_kernel_ids=[kernels[i].kernel_id for i in pareto_idx],
            minimax_kernel_id=kernels[best_single_idx].kernel_id,
            minimax_worst_regret=round(float(worst_per_kernel[best_single_idx]), 4),
            nash_kernel_weights=nash_k_weights,
            nash_distribution_weights=nash_d_weights,
            nash_expected_regret=game_val,
            history=history,
        )
