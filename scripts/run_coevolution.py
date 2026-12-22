from __future__ import annotations

import argparse
from coevolution.coevolution_loop import AdversarialCoEvolutionEngine
from coevolution.config import CoEvolutionConfig
from coevolution.hardware_model import GPUGroupByCostModel
from coevolution.kernel_mutator import LLMKernelMutator
from coevolution.oracle import BitExactCPUOracle


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Minimax Adversarial Co-Evolution for GPU Group-By")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--num-rows", type=int, default=40000)
    parser.add_argument("--gpu-profile", type=str, default="a100", choices=["a100", "h100", "rtx5070ti", "l40s"])
    parser.add_argument("--out", type=str, default="", help="Optional JSON output path")
    args = parser.parse_args()

    cfg = CoEvolutionConfig(rounds=args.rounds, num_rows=args.num_rows, gpu_profile=args.gpu_profile)
    oracle = BitExactCPUOracle()
    mutator = LLMKernelMutator(oracle=oracle, cost_model=GPUGroupByCostModel(args.gpu_profile))
    engine = AdversarialCoEvolutionEngine(mutator=mutator, cfg=cfg)
    report = engine.run()

    print(f"Target Hardware       : {report.gpu_profile}")
    print(f"C++17 Bit-Exact Oracle: {'ACTIVE' if oracle.using_cpp_backend else 'NumPy fallback'}")
    print(f"Kernel Population     : {len(report.kernels)} verified kernels")
    print(f"Adversarial Workloads : {len(report.distributions)} distributions")
    print(f"Pareto Frontier ({len(report.pareto_kernel_ids)})   : {report.pareto_kernel_ids}")
    print(f"Minimax Single Kernel : {report.minimax_kernel_id} (worst-case regret={report.minimax_worst_regret}x)")
    print(f"Nash Mixed Equilibrium: expected regret={report.nash_expected_regret}x")
    print(f"Nash Kernel Weights   : {report.nash_kernel_weights}")

    if args.out:
        report.save_json(args.out)
        print(f"Saved report JSON to {args.out}")


if __name__ == "__main__":
    main()
