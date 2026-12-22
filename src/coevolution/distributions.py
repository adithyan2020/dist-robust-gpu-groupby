from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class DistributionSpec:
    """Parameterized genome of an adversarial key distribution."""

    name: str
    family: str  # uniform | zipf | heavy_hitter | hash_collision | bitmask_collision | clustered | bimodal | sawtooth | shifting
    cardinality: int
    skew_param: float = 0.0
    stride: int = 1
    cluster_blocks: int = 16
    seed: int = 42


SKETCH_FEATURES: List[str] = [
    "log_n",
    "unique_ratio",
    "norm_entropy",
    "gini",
    "top1_mass",
    "top4_mass",
    "top16_mass",
    "run_ratio",
    "lowbit_collision_risk",
    "highbit_collision_risk",
    "key_range_log",
    "hot_concentration_ratio",
]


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
        hot_frac = min(0.96, max(0.20, spec.skew_param))
        n_hot = int(num_rows * hot_frac)
        n_cold = num_rows - n_hot
        hot_keys = rng.integers(0, min(4, card), size=n_hot, dtype=np.int64)
        cold_keys = rng.integers(4, max(5, card), size=n_cold, dtype=np.int64)
        keys = np.concatenate([hot_keys, cold_keys])
        rng.shuffle(keys)
    elif spec.family == "hash_collision":
        # Crafted power-of-two stride multiples attacking modulo-mask hash tables
        base = rng.integers(0, card, size=num_rows, dtype=np.int64)
        stride = max(64, spec.stride)
        keys = base * np.int64(stride)
    elif spec.family == "bitmask_collision":
        # All keys share identical lower 10 bits and upper 16 bits, varying only in middle band
        mid = rng.integers(0, card, size=num_rows, dtype=np.int64)
        keys = (mid << np.int64(10)) | np.int64(0x2A5)
    elif spec.family == "clustered":
        # Piecewise sorted runs simulating time-ordered or partition-sorted tables
        blocks = max(1, min(spec.cluster_blocks, num_rows))
        keys = rng.integers(0, card, size=num_rows, dtype=np.int64)
        chunk = max(1, num_rows // blocks)
        for start in range(0, num_rows, chunk):
            keys[start : start + chunk].sort()
    elif spec.family == "bimodal":
        hot_frac = min(0.85, max(0.30, spec.skew_param if spec.skew_param > 0 else 0.50))
        n_low = int(num_rows * hot_frac)
        n_high = num_rows - n_low
        low_keys = rng.integers(0, min(8, card), size=n_low, dtype=np.int64)
        high_keys = rng.integers(10_000, 10_000 + card, size=n_high, dtype=np.int64)
        keys = np.concatenate([low_keys, high_keys])
        rng.shuffle(keys)
    elif spec.family == "sawtooth":
        # Deterministic periodic wave that induces warp-level synchronization stalls
        period = max(4, min(card, spec.stride if spec.stride > 4 else 64))
        idx = np.arange(num_rows, dtype=np.int64)
        keys = (idx % period) + (idx // (period * 16)) * period
    elif spec.family == "shifting":
        # Non-stationary regime: first half heavy-hitter, second half uniform high-cardinality
        half = num_rows // 2
        hot = rng.integers(0, min(4, card), size=half, dtype=np.int64)
        cold = rng.integers(100, 100 + card, size=num_rows - half, dtype=np.int64)
        keys = np.concatenate([hot, cold])
    else:
        raise ValueError(f"Unsupported distribution family: {spec.family}")

    values = rng.integers(-5000, 5000, size=num_rows, dtype=np.int64)
    return keys, values


def estimate_top_k_hot_keys(keys: np.ndarray, k: int = 8, sample_size: int = 4096) -> np.ndarray:
    """Fast O(1) strided sample heavy-hitter detector for Tier-1 register slots."""
    n = len(keys)
    if n == 0:
        return np.zeros(k, dtype=np.int64)
    step = max(1, n // sample_size)
    sample = keys[::step][:sample_size]
    uniq, counts = np.unique(sample, return_counts=True)
    order = np.argsort(-counts)
    top = uniq[order[:k]]
    if len(top) < k:
        pad = np.full(k - len(top), np.iinfo(np.int64).min + 1, dtype=np.int64)
        top = np.concatenate([top, pad])
    return top.astype(np.int64)


def extract_distribution_sketch(keys: np.ndarray, sample_size: int = 2048) -> Dict[str, float]:
    """
    O(1)-bounded runtime sketch extractor feeding the ML Runtime Dispatcher.
    Extracts 12 statistical, information-theoretic, and bit-level structural features
    using strided subsampling so dispatch overhead remains sub-millisecond.
    """
    n = len(keys)
    if n == 0:
        return {feat: 0.0 for feat in SKETCH_FEATURES}

    step = max(1, n // sample_size)
    sample = keys[::step][:sample_size]
    m = len(sample)

    uniq, counts = np.unique(sample, return_counts=True)
    probs = counts.astype(np.float64) / float(m)
    num_unique = len(counts)

    entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
    max_ent = math.log2(max(2, num_unique))
    norm_entropy = entropy / max_ent if max_ent > 0 else 0.0

    sorted_c = np.sort(counts.astype(np.float64))
    idx = np.arange(1, num_unique + 1, dtype=np.float64)
    gini = (
        float(
            (2.0 * np.sum(idx * sorted_c)) / (num_unique * np.sum(sorted_c))
            - (num_unique + 1.0) / num_unique
        )
        if num_unique > 1
        else 1.0
    )

    sorted_p = np.sort(probs)
    top1_mass = float(sorted_p[-1])
    top4_mass = float(sorted_p[-4:].sum())
    top16_mass = float(sorted_p[-16:].sum())
    run_ratio = float(np.mean(sample[1:] == sample[:-1])) if m > 1 else 0.0

    # Low-bit collision risk (bottom 6 bits concentrated -> modulo-64 hash collision)
    low_bits = sample & np.int64(63)
    _, lb_counts = np.unique(low_bits, return_counts=True)
    lowbit_collision_risk = float(lb_counts.max() / float(m))

    # High-bit collision risk (upper bits uniform/constant when range is small)
    shifted = (sample >> np.int64(10)) & np.int64(63)
    _, hb_counts = np.unique(shifted, return_counts=True)
    highbit_collision_risk = float(hb_counts.max() / float(m))

    key_span = int(sample.max()) - int(sample.min())
    key_range_log = math.log2(max(2, key_span + 1))

    # Ratio of top-4 mass to uniform expectation
    expected_top4 = min(1.0, 4.0 / max(1, num_unique))
    hot_concentration = min(1.0, (top4_mass - expected_top4) / max(1e-6, 1.0 - expected_top4)) if top4_mass > expected_top4 else 0.0

    return {
        "log_n": round(math.log2(max(2, n)), 4),
        "unique_ratio": round(num_unique / float(m), 6),
        "norm_entropy": round(norm_entropy, 6),
        "gini": round(max(0.0, gini), 6),
        "top1_mass": round(top1_mass, 6),
        "top4_mass": round(top4_mass, 6),
        "top16_mass": round(top16_mass, 6),
        "run_ratio": round(run_ratio, 6),
        "lowbit_collision_risk": round(lowbit_collision_risk, 6),
        "highbit_collision_risk": round(highbit_collision_risk, 6),
        "key_range_log": round(key_range_log, 4),
        "hot_concentration_ratio": round(max(0.0, hot_concentration), 6),
    }


def mutate_adversarial_distribution(
    parent: DistributionSpec, generation: int, rng: np.random.Generator
) -> DistributionSpec:
    """Mutate a distribution genome to probe sharper skew, collisions, or cardinality cliffs."""
    families = [
        "uniform",
        "zipf",
        "heavy_hitter",
        "hash_collision",
        "bitmask_collision",
        "clustered",
        "bimodal",
        "sawtooth",
        "shifting",
    ]
    new_family = parent.family if rng.random() < 0.65 else str(rng.choice(families))
    card_scale = float(rng.choice([0.5, 1.0, 2.0, 4.0]))
    new_card = int(np.clip(int(parent.cardinality * card_scale), 16, 131_072))

    if new_family == "zipf":
        new_skew = float(np.clip(parent.skew_param + rng.uniform(-0.25, 0.45), 1.10, 2.80))
    elif new_family in ("heavy_hitter", "bimodal"):
        base_s = parent.skew_param if 0.2 <= parent.skew_param <= 0.95 else 0.70
        new_skew = float(np.clip(base_s + rng.uniform(-0.10, 0.15), 0.30, 0.95))
    else:
        new_skew = parent.skew_param

    new_stride = int(rng.choice([64, 128, 256, 512, 1024]))
    return replace(
        parent,
        name=f"adv_{new_family}_g{generation}_{int(rng.integers(100, 999))}",
        family=new_family,
        cardinality=new_card,
        skew_param=round(new_skew, 3),
        stride=new_stride,
        cluster_blocks=int(rng.choice([1, 4, 16, 64])),
        seed=parent.seed + generation * 31 + int(rng.integers(1, 50)),
    )


def default_adversarial_suite() -> List[DistributionSpec]:
    return [
        DistributionSpec("uniform_high_card", "uniform", cardinality=65536, seed=11),
        DistributionSpec("uniform_low_card", "uniform", cardinality=64, seed=12),
        DistributionSpec("zipf_moderate", "zipf", cardinality=16384, skew_param=1.35, seed=13),
        DistributionSpec("zipf_extreme", "zipf", cardinality=32768, skew_param=2.25, seed=14),
        DistributionSpec("heavy_hitter_85", "heavy_hitter", cardinality=32768, skew_param=0.85, seed=15),
        DistributionSpec("stride_collision_256", "hash_collision", cardinality=4096, stride=256, seed=16),
        DistributionSpec("bitmask_collision_10b", "bitmask_collision", cardinality=4096, seed=17),
        DistributionSpec("clustered_sorted_runs", "clustered", cardinality=4096, cluster_blocks=4, seed=18),
        DistributionSpec("bimodal_skew_70", "bimodal", cardinality=32768, skew_param=0.70, seed=19),
        DistributionSpec("sawtooth_periodic", "sawtooth", cardinality=2048, stride=128, seed=20),
        DistributionSpec("shifting_nonstationary", "shifting", cardinality=32768, seed=21),
    ]
