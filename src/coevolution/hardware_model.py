from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from coevolution.config import GPUHardwareProfile, get_gpu_profile
from coevolution.distributions import extract_distribution_sketch


@dataclass(frozen=True)
class KernelCandidate:
    """Genotype representing an evolved CUDA C++ Group-By kernel configuration."""

    kernel_id: str
    family: str  # global_hash | warp_agg_hash | shared_privatized | warp_sort_reduce | heavy_hitter_hybrid | partitioned_radix
    block_size: int = 256
    shared_slots: int = 512
    warp_aggregate: bool = True
    hot_register_slots: int = 4
    radix_partitions: int = 64
    hash_fn: str = "splitmix64"  # splitmix64 | murmur3 | fibonacci
    generation: int = 0
    parent_id: str = "seed"


class GPUGroupByCostModel:
    """
    Calibrated analytical GPU execution cost model parameterized by real hardware
    specs (HBM bandwidth, L2 cache capacity, SM count, atomic throughput).

    Models five distinct physical bottlenecks observed on GPU Group-By workloads:
      1. Streaming HBM key/value read bandwidth floor
      2. L2/HBM global atomic serialization under Zipfian / heavy-hitter contention
      3. Hash-collision linear probing amplification when non-avalanche hashes face strides
      4. Shared-memory hash table overflow & spill rate when cardinality > shared_slots
      5. Radix-partitioning two-pass memory traffic vs L2 locality benefit
    """

    def __init__(self, profile: str | GPUHardwareProfile = "a100") -> None:
        self.profile = get_gpu_profile(profile) if isinstance(profile, str) else profile

    def estimate_latency_ms(
        self,
        candidate: KernelCandidate,
        keys: np.ndarray,
        sketch: Dict[str, float] | None = None,
    ) -> float:
        sk = sketch or extract_distribution_sketch(keys)
        n = max(1, len(keys))

        # Bytes streamed: int64 key + int64 value = 16 bytes/row
        bytes_read = n * 16.0
        # Base memory-bound floor (ms) with realistic ~72% achievable HBM efficiency
        hbm_floor_ms = (bytes_read / (self.profile.hbm_bandwidth_gbps * 1e6 * 0.72))
        # Kernel launch & synchronization fixed floor (~0.025 ms)
        launch_floor = 0.025
        # Normalize scaling for clear differentiation even on moderate benchmark sizes
        work_unit = max(hbm_floor_ms, 0.35 * (n / 100_000.0) * (2039.0 / self.profile.hbm_bandwidth_gbps))

        atomic_div = self.profile.atomic_throughput_scale
        avalanche = candidate.hash_fn in ("splitmix64", "murmur3")
        coll_risk = sk["lowbit_collision_risk"]
        collision_mult = (1.0 + 0.35 * coll_risk) if avalanche else (1.0 + 9.5 * (coll_risk**1.5))

        block_eff = 0.96 if candidate.block_size in (256, 512) else 1.07

        if candidate.family == "global_hash":
            # Pure global atomics suffer severe quadratic contention on top1/top4 heavy hitters
            contention = 1.0 + (26.0 * (sk["top1_mass"] ** 2) + 14.0 * (sk["top4_mass"] ** 2)) / atomic_div
            l2_miss = 1.0 + 0.55 * sk["unique_ratio"]
            ms = launch_floor + work_unit * 0.92 * contention * collision_mult * l2_miss * block_eff
            return round(ms, 4)

        if candidate.family == "warp_agg_hash":
            # Warp match_any_sync collapses duplicates inside each warp, strong on runs & medium skew
            warp_collapse = max(0.18, 1.0 - 0.72 * sk["run_ratio"] - 0.35 * sk["top4_mass"])
            contention = 1.0 + (9.0 * (sk["top1_mass"] ** 2) + 5.0 * (sk["top4_mass"] ** 2)) * warp_collapse / atomic_div
            shfl_overhead = 1.14
            ms = launch_floor + work_unit * shfl_overhead * contention * collision_mult * block_eff
            return round(ms, 4)

        if candidate.family == "shared_privatized":
            # Fast when distinct keys fit in block shared memory; degrades sharply when spilling
            est_working_set = sk["unique_ratio"] * 2048.0
            occupancy_ratio = est_working_set / max(32.0, float(candidate.shared_slots))
            spill_penalty = 1.0 + 4.8 * max(0.0, occupancy_ratio - 0.70) ** 1.35
            smem_bank = 1.0 + 0.25 * sk["top1_mass"]
            flush_cost = 0.08 * (candidate.shared_slots / 512.0)
            ms = launch_floor + work_unit * (0.82 * smem_bank * spill_penalty + flush_cost) * block_eff
            return round(ms, 4)

        if candidate.family == "warp_sort_reduce":
            # Collision-immune bitonic sort + segmented reduction; excels on clustered runs & collision attacks
            sort_cost = 1.62 - 0.68 * sk["run_ratio"] - 0.18 * sk["top4_mass"]
            # Immune to hash-table collision attacks because keys are reduced before global insert
            ms = launch_floor + work_unit * max(0.75, sort_cost) * block_eff
            return round(ms, 4)

        if candidate.family == "heavy_hitter_hybrid":
            # Register-resident top-K bypass eliminates heavy-hitter atomic storms
            slot_cap = min(1.0, candidate.hot_register_slots / 4.0)
            hot_covered = min(0.95, sk["top4_mass"] * slot_cap) if candidate.hot_register_slots >= 4 else sk["top1_mass"]
            cold_frac = max(0.05, 1.0 - hot_covered)
            reg_compare_cost = 0.12 + 0.025 * candidate.hot_register_slots
            cold_tail = cold_frac * (1.05 + 1.15 * sk["unique_ratio"]) * collision_mult
            ms = launch_floor + work_unit * (0.78 + reg_compare_cost + cold_tail) * block_eff
            return round(ms, 4)

        if candidate.family == "partitioned_radix":
            # Two-pass radix scatter + L2-resident per-partition shared aggregation
            # Excels on high-cardinality non-uniform / bimodal / shifting regimes
            part_overhead = 1.48 if candidate.radix_partitions <= 128 else 1.62
            skew_imbalance = 1.0 + 1.8 * (sk["top1_mass"] ** 2)
            l2_benefit = max(0.68, 1.0 - 0.28 * sk["unique_ratio"])
            ms = launch_floor + work_unit * part_overhead * l2_benefit * skew_imbalance * block_eff
            return round(ms, 4)

        raise ValueError(f"Unsupported kernel family: {candidate.family}")
