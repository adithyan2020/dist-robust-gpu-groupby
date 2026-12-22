from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class DistributionSpec:
    name: str
    family: str  # uniform | zipf | heavy_hitter | hash_collision | clustered | bimodal
    cardinality: int
    skew_param: float = 0.0
    stride: int = 1
    seed: int = 42


def generate_workload(
    spec: DistributionSpec, num_rows: int = 65536
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate deterministic (keys, values) int64 arrays matching an adversarial distribution."""
    rng = np.random.default_rng(spec.seed)
    card = max(2, spec.cardinality)

    if spec.family == "uniform":
        keys = rng.integers(0, card, size=num_rows, dtype=np.int64)
    elif spec.family == "zipf":
        alpha = max(1.05, spec.skew_param)
        ranks = np.arange(1, card + 1, dtype=np.float64)
        weights = 1.0 / np.power(ranks, alpha)
        weights /= weights.sum()
        keys = rng.choice(card, size=num_rows, replace=True, p=weights).astype(np.int64)
    elif spec.family == "heavy_hitter":
        hot_frac = min(0.95, max(0.2, spec.skew_param))
        n_hot = int(num_rows * hot_frac)
        n_cold = num_rows - n_hot
        hot_keys = rng.integers(0, min(4, card), size=n_hot, dtype=np.int64)
        cold_keys = rng.integers(4, max(5, card), size=n_cold, dtype=np.int64)
        keys = np.concatenate([hot_keys, cold_keys])
        rng.shuffle(keys)
    elif spec.family == "hash_collision":
        # Crafted stride multiples targeting modulo-power-of-two table slots
        base = rng.integers(0, card, size=num_rows, dtype=np.int64)
        stride = max(64, spec.stride)
        keys = base * np.int64(stride)
    elif spec.family == "clustered":
        keys = rng.integers(0, card, size=num_rows, dtype=np.int64)
        keys.sort()
    elif spec.family == "bimodal":
        n_low = num_rows // 2
        n_high = num_rows - n_low
        low_keys = rng.integers(0, min(8, card), size=n_low, dtype=np.int64)
        high_keys = rng.integers(1000, 1000 + card, size=n_high, dtype=np.int64)
        keys = np.concatenate([low_keys, high_keys])
        rng.shuffle(keys)
    else:
        raise ValueError(f"Unsupported distribution family: {spec.family}")

    values = rng.integers(-1000, 1000, size=num_rows, dtype=np.int64)
    return keys, values


def extract_distribution_sketch(keys: np.ndarray, sample_size: int = 2048) -> Dict[str, float]:
    """
    O(1)-bounded runtime sketch extractor for the ML dispatcher.
    Computes entropy, Gini skew, top-4 heavy-hitter mass, sample cardinality ratio,
    adjacent run-length ratio, and low-bit stride collision risk.
    """
    n = len(keys)
    if n == 0:
        return {
            "log_n": 0.0,
            "unique_ratio": 0.0,
            "norm_entropy": 0.0,
            "gini": 0.0,
            "top4_mass": 0.0,
            "run_ratio": 0.0,
            "lowbit_collision_risk": 0.0,
        }

    step = max(1, n // sample_size)
    sample = keys[::step][:sample_size]
    m = len(sample)

    _, counts = np.unique(sample, return_counts=True)
    probs = counts.astype(np.float64) / float(m)
    num_unique = len(counts)

    entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
    max_ent = math.log2(max(2, num_unique))
    norm_entropy = entropy / max_ent if max_ent > 0 else 0.0

    # Gini index over sorted group counts
    sorted_c = np.sort(counts.astype(np.float64))
    idx = np.arange(1, num_unique + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx * sorted_c)) / (num_unique * np.sum(sorted_c)) - (num_unique + 1.0) / num_unique) if num_unique > 1 else 1.0

    top4_mass = float(np.sort(probs)[-4:].sum())
    run_ratio = float(np.mean(sample[1:] == sample[:-1])) if m > 1 else 0.0

    # Detect crafted power-of-two stride collision attacks (low 6 bits concentrated)
    low_bits = sample & 63
    _, lb_counts = np.unique(low_bits, return_counts=True)
    lowbit_collision_risk = float(lb_counts.max() / float(m))

    return {
        "log_n": round(math.log2(max(2, n)), 4),
        "unique_ratio": round(num_unique / float(m), 6),
        "norm_entropy": round(norm_entropy, 6),
        "gini": round(max(0.0, gini), 6),
        "top4_mass": round(top4_mass, 6),
        "run_ratio": round(run_ratio, 6),
        "lowbit_collision_risk": round(lowbit_collision_risk, 6),
    }


def default_adversarial_suite() -> List[DistributionSpec]:
    return [
        DistributionSpec("uniform_high_card", "uniform", cardinality=32768, seed=11),
        DistributionSpec("uniform_low_card", "uniform", cardinality=64, seed=12),
        DistributionSpec("zipf_moderate", "zipf", cardinality=8192, skew_param=1.35, seed=13),
        DistributionSpec("zipf_extreme", "zipf", cardinality=16384, skew_param=2.20, seed=14),
        DistributionSpec("heavy_hitter_80", "heavy_hitter", cardinality=16384, skew_param=0.80, seed=15),
        DistributionSpec("stride_collision_64", "hash_collision", cardinality=4096, stride=256, seed=16),
        DistributionSpec("clustered_runs", "clustered", cardinality=2048, seed=17),
        DistributionSpec("bimodal_skew", "bimodal", cardinality=16384, seed=18),
    ]
