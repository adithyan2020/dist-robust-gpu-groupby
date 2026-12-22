from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from coevolution.coevolution_loop import AdversarialCoEvolutionEngine
from coevolution.config import CoEvolutionConfig
from coevolution.dispatcher import MLRuntimeDispatcher
from coevolution.distributions import default_adversarial_suite, generate_workload
from coevolution.hardware_model import GPUGroupByCostModel
from coevolution.kernel_mutator import LLMKernelMutator
from coevolution.oracle import BitExactCPUOracle


def run_ablation(num_rows: int = 25000, gpu_profile: str = "a100") -> dict:
    cost_model = GPUGroupByCostModel(gpu_profile)
    oracle = BitExactCPUOracle()
    coevo = AdversarialCoEvolutionEngine(
        mutator=LLMKernelMutator(oracle=oracle, cost_model=cost_model),
        cfg=CoEvolutionConfig(rounds=4, num_rows=num_rows, gpu_profile=gpu_profile),
    ).run()

    dispatcher = MLRuntimeDispatcher(
        kernels=coevo.kernels,
        cost_model=cost_model,
        minimax_kernel_id=coevo.minimax_kernel_id,
    )
    X, y, lat_table = dispatcher.build_training_dataset(num_workloads=108, num_rows=num_rows // 2)
    dispatcher.fit_and_select_best(X, y, lat_table)

    suite = default_adversarial_suite()
    strategies = {
        "static_global_fibonacci": [],
        "static_global_splitmix64": [],
        "static_shared_privatized": [],
        "static_minimax_evolved": [],
        "ml_runtime_dispatcher": [],
    }

    by_id = {k.kernel_id: k for k in coevo.kernels}
    k_fib = by_id["k_global_fib_v0"]
    k_sm64 = by_id["k_global_sm64_v0"]
    k_shared = by_id["k_shared_512_v0"]
    k_minimax = by_id[coevo.minimax_kernel_id]

    for spec in suite:
        keys, _ = generate_workload(spec, num_rows=num_rows)
        oracle_best = min(cost_model.estimate_latency_ms(k, keys) for k in coevo.kernels)
        chosen, _, _, _ = dispatcher.dispatch(keys)

        strategies["static_global_fibonacci"].append(cost_model.estimate_latency_ms(k_fib, keys) / oracle_best)
        strategies["static_global_splitmix64"].append(cost_model.estimate_latency_ms(k_sm64, keys) / oracle_best)
        strategies["static_shared_privatized"].append(cost_model.estimate_latency_ms(k_shared, keys) / oracle_best)
        strategies["static_minimax_evolved"].append(cost_model.estimate_latency_ms(k_minimax, keys) / oracle_best)
        strategies["ml_runtime_dispatcher"].append(cost_model.estimate_latency_ms(chosen, keys) / oracle_best)

    summary = {}
    for name, regs in strategies.items():
        arr = np.array(regs, dtype=np.float64)
        summary[name] = {
            "mean_regret": round(float(np.mean(arr)), 4),
            "p95_regret": round(float(np.percentile(arr, 95)), 4),
            "worst_regret": round(float(np.max(arr)), 4),
        }
    return {
        "gpu_profile": cost_model.profile.name,
        "num_distributions": len(suite),
        "minimax_kernel": coevo.minimax_kernel_id,
        "strategies": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Static vs Minimax vs ML Dispatcher Ablation Study")
    parser.add_argument("--num-rows", type=int, default=25000)
    parser.add_argument("--gpu-profile", type=str, default="a100")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    res = run_ablation(num_rows=args.num_rows, gpu_profile=args.gpu_profile)
    print(f"Ablation Study on {res['gpu_profile']} ({res['num_distributions']} adversarial distributions)")
    print(f"{'Strategy':28s} | {'Mean Regret':11s} | {'p95 Regret':10s} | {'Worst Regret':12s}")
    print("-" * 70)
    for strat, m in res["strategies"].items():
        print(f"{strat:28s} | {m['mean_regret']:10.3f}x | {m['p95_regret']:9.3f}x | {m['worst_regret']:11.3f}x")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
