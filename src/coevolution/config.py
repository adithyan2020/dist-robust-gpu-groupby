from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class GPUHardwareProfile:
    """Calibrated architectural parameters for target NVIDIA GPUs."""

    name: str
    compute_capability: str
    num_sms: int
    hbm_bandwidth_gbps: float
    l2_cache_mb: float
    shared_mem_per_sm_kb: int
    atomic_throughput_scale: float  # Higher = better L2 atomic coalescing
    warp_size: int = 32


GPU_PROFILES: Dict[str, GPUHardwareProfile] = {
    "a100": GPUHardwareProfile(
        name="NVIDIA A100-SXM4-80GB",
        compute_capability="8.0",
        num_sms=108,
        hbm_bandwidth_gbps=2039.0,
        l2_cache_mb=40.0,
        shared_mem_per_sm_kb=164,
        atomic_throughput_scale=1.15,
    ),
    "h100": GPUHardwareProfile(
        name="NVIDIA H100-SXM5-80GB",
        compute_capability="9.0",
        num_sms=132,
        hbm_bandwidth_gbps=3350.0,
        l2_cache_mb=50.0,
        shared_mem_per_sm_kb=228,
        atomic_throughput_scale=1.45,
    ),
    "rtx5070ti": GPUHardwareProfile(
        name="NVIDIA GeForce RTX 5070 Ti Laptop",
        compute_capability="12.0",
        num_sms=46,
        hbm_bandwidth_gbps=672.0,
        l2_cache_mb=36.0,
        shared_mem_per_sm_kb=128,
        atomic_throughput_scale=1.00,
    ),
    "l40s": GPUHardwareProfile(
        name="NVIDIA L40S-48GB",
        compute_capability="8.9",
        num_sms=142,
        hbm_bandwidth_gbps=864.0,
        l2_cache_mb=96.0,
        shared_mem_per_sm_kb=100,
        atomic_throughput_scale=1.10,
    ),
}


@dataclass(frozen=True)
class CoEvolutionConfig:
    rounds: int = 5
    num_rows: int = 40_000
    gpu_profile: str = "a100"
    nash_iterations: int = 400
    max_archive_size: int = 12
    ood_confidence_threshold: float = 0.55
    seed: int = 42


def get_gpu_profile(name: str) -> GPUHardwareProfile:
    key = name.lower().strip()
    if key not in GPU_PROFILES:
        raise ValueError(f"Unknown GPU profile '{name}'. Available: {sorted(GPU_PROFILES)}")
    return GPU_PROFILES[key]
