from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from coevolution.distributions import (
    DistributionSpec,
    extract_distribution_sketch,
    generate_workload,
)
from coevolution.kernel_mutator import KernelCandidate, LLMKernelMutator

FEATURE_COLUMNS = [
    "log_n",
    "unique_ratio",
    "norm_entropy",
    "gini",
    "top4_mass",
    "run_ratio",
    "lowbit_collision_risk",
]


class MLRuntimeDispatcher:
    """
    Lightweight ML runtime dispatcher predicting the optimal GPU Group-By kernel
    from fast O(1) sample distribution sketches.
    """

    def __init__(self, mutator: LLMKernelMutator | None = None, seed: int = 42) -> None:
        self.mutator = mutator or LLMKernelMutator()
        self.kernels: List[KernelCandidate] = self.mutator.seed_population()
        self.clf = RandomForestClassifier(
            n_estimators=64, max_depth=8, random_state=seed, n_jobs=1
        )
        self._is_trained = False

    @staticmethod
    def _sketch_to_vec(sketch: Dict[str, float]) -> np.ndarray:
        return np.array([sketch[col] for col in FEATURE_COLUMNS], dtype=np.float64)

    def build_training_dataset(
        self, num_workloads: int = 80, num_rows: int = 12000, seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        families = ["uniform", "zipf", "heavy_hitter", "hash_collision", "clustered", "bimodal"]
        X_rows: List[np.ndarray] = []
        y_rows: List[int] = []

        for idx in range(num_workloads):
            fam = families[idx % len(families)]
            card = int(rng.choice([32, 128, 1024, 8192, 32768]))
            skew = float(rng.uniform(0.35, 0.90) if fam == "heavy_hitter" else rng.uniform(1.1, 2.4))
            spec = DistributionSpec(
                name=f"train_{idx}",
                family=fam,
                cardinality=card,
                skew_param=skew,
                stride=int(rng.choice([64, 128, 256, 512])),
                seed=seed + idx,
            )
            keys, _ = generate_workload(spec, num_rows=num_rows)
            sketch = extract_distribution_sketch(keys)
            latencies = [self.mutator.estimate_kernel_latency_ms(k, keys, sketch) for k in self.kernels]
            best_idx = int(np.argmin(latencies))

            X_rows.append(self._sketch_to_vec(sketch))
            y_rows.append(best_idx)

        return np.vstack(X_rows), np.array(y_rows, dtype=np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> float:
        self.clf.fit(X, y)
        self._is_trained = True
        return round(float(self.clf.score(X, y)), 4)

    def dispatch(self, keys: np.ndarray) -> Tuple[KernelCandidate, float]:
        if not self._is_trained:
            raise RuntimeError("Dispatcher must be trained before calling dispatch().")
        t0 = time.perf_counter()
        sketch = extract_distribution_sketch(keys)
        pred_idx = int(self.clf.predict(self._sketch_to_vec(sketch).reshape(1, -1))[0])
        overhead_ms = (time.perf_counter() - t0) * 1000.0
        return self.kernels[pred_idx], round(overhead_ms, 4)
