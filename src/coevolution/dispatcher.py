from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import StratifiedKFold

from coevolution.distributions import (
    DistributionSpec,
    SKETCH_FEATURES,
    extract_distribution_sketch,
    generate_workload,
)
from coevolution.hardware_model import GPUGroupByCostModel, KernelCandidate
from coevolution.kernel_mutator import LLMKernelMutator


@dataclass(frozen=True)
class DispatcherEvalReport:
    model_name: str
    cv_accuracy: float
    mean_latency_regret: float
    p95_latency_regret: float
    worst_latency_regret: float
    median_dispatch_ms: float
    ood_fallback_count: int
    feature_importances: Dict[str, float]


class MLRuntimeDispatcher:
    """
    Regret-aware ML runtime dispatcher selecting the optimal evolved GPU Group-By
    kernel from O(1) distribution sketches with OOD fallback to the minimax kernel.

    Compares multiple tabular classifiers (RandomForest, GradientBoosting, ExtraTrees)
    using both accuracy and actual latency regret (T_pred / T_oracle).
    """

    def __init__(
        self,
        kernels: Optional[List[KernelCandidate]] = None,
        cost_model: Optional[GPUGroupByCostModel] = None,
        minimax_kernel_id: Optional[str] = None,
        ood_threshold: float = 0.50,
        seed: int = 42,
    ) -> None:
        self.cost_model = cost_model or GPUGroupByCostModel("a100")
        self.kernels: List[KernelCandidate] = kernels or LLMKernelMutator(
            cost_model=self.cost_model
        ).seed_population()
        self.minimax_kernel_id = minimax_kernel_id or self.kernels[-1].kernel_id
        self.ood_threshold = ood_threshold
        self.seed = seed

        self.model_name = "RandomForest"
        self.clf = RandomForestClassifier(
            n_estimators=96, max_depth=10, random_state=seed, n_jobs=1
        )
        self._class_to_kernel_idx: List[int] = []
        self._is_trained = False

    @staticmethod
    def _sketch_to_vec(sketch: Dict[str, float]) -> np.ndarray:
        return np.array([sketch[col] for col in SKETCH_FEATURES], dtype=np.float64)

    def _get_minimax_kernel(self) -> KernelCandidate:
        for k in self.kernels:
            if k.kernel_id == self.minimax_kernel_id:
                return k
        return self.kernels[0]

    def build_training_dataset(
        self, num_workloads: int = 120, num_rows: int = 16_000, seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Synthesize labeled workload sketches across all 9 adversarial families.
        Returns (X_features, y_best_kernel_idx, latency_table).
        """
        rng = np.random.default_rng(seed)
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
        X_rows: List[np.ndarray] = []
        y_rows: List[int] = []
        lat_rows: List[List[float]] = []

        for idx in range(num_workloads):
            fam = families[idx % len(families)]
            card = int(rng.choice([32, 128, 512, 4096, 16384, 65536]))
            skew = (
                float(rng.uniform(0.35, 0.92))
                if fam in ("heavy_hitter", "bimodal")
                else float(rng.uniform(1.15, 2.50))
            )
            spec = DistributionSpec(
                name=f"train_{fam}_{idx}",
                family=fam,
                cardinality=card,
                skew_param=skew,
                stride=int(rng.choice([64, 128, 256, 512])),
                cluster_blocks=int(rng.choice([1, 4, 16, 64])),
                seed=seed + idx * 17,
            )
            keys, _ = generate_workload(spec, num_rows=num_rows)
            sketch = extract_distribution_sketch(keys)
            lats = [self.cost_model.estimate_latency_ms(k, keys, sketch) for k in self.kernels]
            best_idx = int(np.argmin(lats))

            X_rows.append(self._sketch_to_vec(sketch))
            y_rows.append(best_idx)
            lat_rows.append(lats)

        return (
            np.vstack(X_rows),
            np.array(y_rows, dtype=np.int64),
            np.array(lat_rows, dtype=np.float64),
        )

    def fit_and_select_best(
        self, X: np.ndarray, y: np.ndarray, lat_table: np.ndarray
    ) -> Tuple[DispatcherEvalReport, Dict[str, float]]:
        """
        Benchmark RandomForest, ExtraTrees, and GradientBoosting via stratified CV,
        selecting the model with lowest mean latency regret.
        """
        candidates = {
            "RandomForest": RandomForestClassifier(
                n_estimators=96, max_depth=10, random_state=self.seed, n_jobs=1
            ),
            "ExtraTrees": ExtraTreesClassifier(
                n_estimators=96, max_depth=10, random_state=self.seed, n_jobs=1
            ),
            "GradientBoosting": GradientBoostingClassifier(
                n_estimators=80, max_depth=4, learning_rate=0.08, random_state=self.seed
            ),
        }

        uniq, counts = np.unique(y, return_counts=True)
        n_splits = max(2, min(5, int(counts.min()))) if len(uniq) > 1 else 2

        model_regrets: Dict[str, float] = {}
        best_name = "RandomForest"
        best_regret = float("inf")
        best_cv_acc = 0.0
        best_all_regrets: List[float] = []

        for name, estimator in candidates.items():
            if len(uniq) < 2 or int(counts.min()) < 2:
                estimator.fit(X, y)
                preds = estimator.predict(X)
                accs = [float(np.mean(preds == y))]
                regs = [
                    lat_table[i, preds[i]] / max(1e-9, lat_table[i].min()) for i in range(len(y))
                ]
            else:
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
                accs = []
                regs = []
                for tr_idx, va_idx in skf.split(X, y):
                    estimator.fit(X[tr_idx], y[tr_idx])
                    preds = estimator.predict(X[va_idx])
                    accs.append(float(np.mean(preds == y[va_idx])))
                    for row_pos, pred_k in zip(va_idx, preds):
                        regs.append(
                            float(lat_table[row_pos, pred_k] / max(1e-9, lat_table[row_pos].min()))
                        )

            mean_reg = float(np.mean(regs))
            model_regrets[name] = round(mean_reg, 4)
            if mean_reg < best_regret:
                best_regret = mean_reg
                best_name = name
                best_cv_acc = float(np.mean(accs))
                best_all_regrets = regs

        self.model_name = best_name
        self.clf = candidates[best_name]
        self.clf.fit(X, y)
        self._class_to_kernel_idx = [int(c) for c in self.clf.classes_]
        self._is_trained = True

        imp_raw = getattr(self.clf, "feature_importances_", np.zeros(len(SKETCH_FEATURES)))
        importances = {
            feat: round(float(val), 4)
            for feat, val in sorted(
                zip(SKETCH_FEATURES, imp_raw), key=lambda kv: kv[1], reverse=True
            )
        }

        reg_arr = np.array(best_all_regrets, dtype=np.float64)
        report = DispatcherEvalReport(
            model_name=self.model_name,
            cv_accuracy=round(best_cv_acc, 4),
            mean_latency_regret=round(float(np.mean(reg_arr)), 4),
            p95_latency_regret=round(float(np.percentile(reg_arr, 95)), 4),
            worst_latency_regret=round(float(np.max(reg_arr)), 4),
            median_dispatch_ms=0.0,
            ood_fallback_count=0,
            feature_importances=importances,
        )
        return report, model_regrets

    def dispatch(
        self, keys: np.ndarray, enable_ood_fallback: bool = True
    ) -> Tuple[KernelCandidate, float, float, bool]:
        """
        Select optimal kernel for `keys` at runtime.
        Returns (chosen_kernel, confidence, dispatch_overhead_ms, used_ood_fallback).
        """
        if not self._is_trained:
            raise RuntimeError("Dispatcher must be trained via fit_and_select_best() first.")

        t0 = time.perf_counter()
        sketch = extract_distribution_sketch(keys)
        vec = self._sketch_to_vec(sketch).reshape(1, -1)
        probs = self.clf.predict_proba(vec)[0]
        best_pos = int(np.argmax(probs))
        confidence = float(probs[best_pos])
        overhead_ms = (time.perf_counter() - t0) * 1000.0

        if enable_ood_fallback and confidence < self.ood_threshold:
            return self._get_minimax_kernel(), round(confidence, 4), round(overhead_ms, 4), True

        kernel_idx = self._class_to_kernel_idx[best_pos]
        return self.kernels[kernel_idx], round(confidence, 4), round(overhead_ms, 4), False
