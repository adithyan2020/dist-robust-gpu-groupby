from __future__ import annotations

from pathlib import Path
from coevolution.ir_analyzer import StaticKernelAnalyzer


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "kernels" / "src"
    analyzer = StaticKernelAnalyzer()
    cu_files = sorted(root.glob("*.cu"))
    assert cu_files, f"No .cu files found in {root}"

    print(f"{'CUDA Kernel File':34s} | {'LOC':4s} | {'Atomics':7s} | {'WarpOps':7s} | {'SMEM':4s} | {'Hash':5s} | {'Status'}")
    print("-" * 86)
    all_ok = True
    for f in cu_files:
        d = analyzer.analyze_file(f)
        status = "PASS" if not d.safety_issues else f"FAIL ({d.safety_issues})"
        if d.safety_issues:
            all_ok = False
        print(
            f"{f.name:34s} | {d.lines_of_code:4d} | {d.atomic_ops:7d} | "
            f"{d.warp_intrinsics:7d} | {d.shared_mem_decls:4d} | "
            f"{'YES' if d.uses_avalanche_hash else 'NO':5s} | {status}"
        )

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
