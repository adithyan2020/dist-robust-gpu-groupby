from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class StaticKernelDiagnostics:
    kernel_name: str
    lines_of_code: int
    atomic_ops: int
    warp_intrinsics: int
    shared_mem_decls: int
    sync_barriers: int
    branch_count: int
    unroll_pragmas: int
    uses_avalanche_hash: bool
    divergence_risk_score: float
    atomic_contention_risk: float
    safety_issues: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "kernel_name": self.kernel_name,
            "lines_of_code": self.lines_of_code,
            "atomic_ops": self.atomic_ops,
            "warp_intrinsics": self.warp_intrinsics,
            "shared_mem_decls": self.shared_mem_decls,
            "sync_barriers": self.sync_barriers,
            "branch_count": self.branch_count,
            "unroll_pragmas": self.unroll_pragmas,
            "uses_avalanche_hash": self.uses_avalanche_hash,
            "divergence_risk_score": self.divergence_risk_score,
            "atomic_contention_risk": self.atomic_contention_risk,
            "safety_issues": list(self.safety_issues),
        }


FORBIDDEN_CUDA_TOKENS = (
    "system(",
    "popen(",
    'asm volatile("exit',
    "malloc(",
    "new ",
)


class StaticKernelAnalyzer:
    """
    Static analyzer for CUDA C++ and LLVM/PTX kernel candidates.

    Mirrors the LLVM `GroupByKernelAnalysisPass` metrics locally so the LLM mutator
    can inspect warp intrinsics, atomic density, shared-memory privatization, and
    safety constraints before invoking NVRTC/nvcc on SLURM GPU nodes.
    """

    def analyze_source(self, source: str, kernel_name: str = "unknown") -> StaticKernelDiagnostics:
        lines = [ln.strip() for ln in source.splitlines() if ln.strip() and not ln.strip().startswith("//")]
        loc = max(1, len(lines))

        atomic_ops = len(re.findall(r"\batomic(?:Add|CAS|Min|Max|Exch|AddI64|AddU64|MinI64|MaxI64)\b", source))
        warp_intrinsics = len(
            re.findall(r"\b__(?:shfl_down_sync|shfl_xor_sync|shfl_up_sync|shfl_sync|match_any_sync|ballot_sync|activemask)\b", source)
        )
        shared_mem_decls = len(re.findall(r"\b__shared__\b", source))
        sync_barriers = len(re.findall(r"\b__syncthreads\b", source))
        branch_count = len(re.findall(r"\b(?:if|while|for)\s*\(", source))
        unroll_pragmas = len(re.findall(r"#pragma\s+unroll", source))
        uses_avalanche_hash = bool(re.search(r"splitmix64_hash|murmur3_fmix64", source))

        safety_issues: List[str] = []
        for bad in FORBIDDEN_CUDA_TOKENS:
            if bad in source:
                safety_issues.append(f"Forbidden device construct detected: {bad}")
        if "__global__" not in source:
            safety_issues.append("Missing __global__ kernel entry point.")
        if shared_mem_decls > 0 and sync_barriers == 0:
            safety_issues.append("Shared memory declared without __syncthreads() barrier.")

        divergence_risk = round(min(1.0, branch_count / float(max(10, loc * 0.35))), 4)
        privatization_discount = 0.55 if (shared_mem_decls > 0 or warp_intrinsics >= 2) else 1.0
        atomic_risk = round(min(1.0, (atomic_ops / float(max(4, loc * 0.15))) * privatization_discount), 4)

        return StaticKernelDiagnostics(
            kernel_name=kernel_name,
            lines_of_code=loc,
            atomic_ops=atomic_ops,
            warp_intrinsics=warp_intrinsics,
            shared_mem_decls=shared_mem_decls,
            sync_barriers=sync_barriers,
            branch_count=branch_count,
            unroll_pragmas=unroll_pragmas,
            uses_avalanche_hash=uses_avalanche_hash,
            divergence_risk_score=divergence_risk,
            atomic_contention_risk=atomic_risk,
            safety_issues=safety_issues,
        )

    def analyze_file(self, path: str | Path) -> StaticKernelDiagnostics:
        p = Path(path)
        return self.analyze_source(p.read_text(encoding="utf-8"), kernel_name=p.stem)
