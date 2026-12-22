from __future__ import annotations

import argparse
from coevolution.coevolution_loop import AdversarialCoEvolutionEngine
from coevolution.kernel_mutator import LLMKernelMutator
from coevolution.oracle import BitExactCPUOracle


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Adversarial Co-Evolution for GPU Group-By")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--num-rows", type=int, default=20000)
    args = parser.parse_args()

    oracle = BitExactCPUOracle()
    engine = AdversarialCoEvolutionEngine(LLMKernelMutator(oracle=oracle))
    report = engine.run(rounds=args.rounds, num_rows=args.num_rows)

    print(f"CPU Oracle C++17 Backend Active: {oracle.using_cpp_backend}")
    print(f"Evolved Kernels ({len(report.kernels)}): {[k.kernel_id for k in report.kernels]}")
    print(f"Adversarial Distributions Evaluated: {len(report.distributions)}")
    print(
        f"Best Single Minimax Kernel: {report.minimax_kernel_id} "
        f"(worst-case regret={report.minimax_worst_regret}x)"
    )


if __name__ == "__main__":
    main()
