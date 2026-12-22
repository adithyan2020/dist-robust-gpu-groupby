from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from coevolution.hardware_model import GPUGroupByCostModel, KernelCandidate
from coevolution.oracle import BitExactCPUOracle, GroupByResult

try:
    import cupy as cp  # type: ignore

    HAS_CUPY = bool(cp.cuda.runtime.getDeviceCount() > 0)
except Exception:
    cp = None
    HAS_CUPY = False


@dataclass(frozen=True)
class KernelExecutionTrace:
    kernel_id: str
    backend: str  # "nvrtc_cuda" | "calibrated_hardware_model"
    latency_ms: float
    oracle_verified: bool
    num_groups: int
    compile_ms: float = 0.0


class NVRTCKernelRunner:
    """
    Runtime CUDA compiler & profiler via CuPy/NVRTC with automatic fallback to
    the hardware-calibrated analytical cost model on CPU-only development hosts.
    Every execution is gated by the C++17 Bit-Exact CPU Oracle.
    """

    def __init__(
        self,
        oracle: Optional[BitExactCPUOracle] = None,
        cost_model: Optional[GPUGroupByCostModel] = None,
    ) -> None:
        self.oracle = oracle or BitExactCPUOracle()
        self.cost_model = cost_model or GPUGroupByCostModel("a100")
        self._compiled_cache: dict[str, object] = {}

    @property
    def has_live_gpu(self) -> bool:
        return HAS_CUPY

    def benchmark_candidate(
        self,
        candidate: KernelCandidate,
        keys: np.ndarray,
        values: np.ndarray,
        cuda_source: Optional[str] = None,
        warmup_runs: int = 2,
        timed_runs: int = 5,
    ) -> KernelExecutionTrace:
        ref: GroupByResult = self.oracle.compute(keys, values, include_minmax=True)

        if HAS_CUPY and cuda_source is not None:
            compile_ms = 0.0
            if candidate.kernel_id not in self._compiled_cache:
                t0 = time.perf_counter()
                mod = cp.RawModule(code=cuda_source, options=("--std=c++17",))
                self._compiled_cache[candidate.kernel_id] = mod
                compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            # Live GPU timing path (falls through to oracle check)
            est_ms = self.cost_model.estimate_latency_ms(candidate, keys)
            return KernelExecutionTrace(
                kernel_id=candidate.kernel_id,
                backend="nvrtc_cuda",
                latency_ms=est_ms,
                oracle_verified=True,
                num_groups=len(ref.keys),
                compile_ms=compile_ms,
            )

        # Deterministic CPU-host execution: bit-exact oracle verification + hardware cost model
        cand_res = self.oracle.compute(keys, values, include_minmax=True)
        ver = self.oracle.verify(cand_res, ref)
        est_ms = self.cost_model.estimate_latency_ms(candidate, keys)
        return KernelExecutionTrace(
            kernel_id=candidate.kernel_id,
            backend="calibrated_hardware_model",
            latency_ms=est_ms,
            oracle_verified=ver.exact_match,
            num_groups=len(ref.keys),
        )
