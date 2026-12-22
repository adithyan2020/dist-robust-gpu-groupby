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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & Evaluate Regret-Aware ML Runtime Dispatcher")
    parser.add_argument("--samples", type=int, default=144)
    parser.add_argument("--num-rows", type=int, default=16000)
    parser.add_argument("--gpu-profile", type=str, default="a100", choices=["a100", "h100", "rtx5070ti", "l40s"])
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    cost_model = GPUGroupByCostModel(args.gpu_profile)
    oracle = BitExactCPUOracle()
    coevo = AdversarialCoEvolutionEngine(
        mutator=LLMKernelMutator(oracle=oracle, cost_model=cost_model),
        cfg=CoEvolutionConfig(rounds=3, num_rows=args.num_rows, gpu_profile=args.gpu_profile),
    ).run()

    dispatcher = MLRuntimeDispatcher(
        kernels=coevo.kernels,
        cost_model=cost_model,
        minimax_kernel_id=coevo.minimax_kernel_id,
    )
    X, y, lat_table = dispatcher.build_training_dataset(
        num_workloads=args.samples, num_rows=args.num_rows
    )
    eval_rep, model_regrets = dispatcher.fit_and_select_best(X, y, lat_table)

    print(f"Model Comparison (CV Mean Regret): {model_regrets}")
    print(
        f"Selected Model: {eval_rep.model_name} | CV Acc={eval_rep.cv_accuracy:.4f} | "
        f"Mean Regret={eval_rep.mean_latency_regret}x | p95={eval_rep.p95_latency_regret}x"
    )
    print(f"Top Sketch Features: {dict(list(eval_rep.feature_importances.items())[:5])}")

    overheads = []
    suite_regrets = []
    fallbacks = 0
    for spec in default_adversarial_suite():
        keys, _ = generate_workload(spec, num_rows=args.num_rows)
        chosen, conf, ms, used_fb = dispatcher.dispatch(keys)
        overheads.append(ms)
        fallbacks += int(used_fb)
        lats = [cost_model.estimate_latency_ms(k, keys) for k in coevo.kernels]
        chosen_ms = cost_model.estimate_latency_ms(chosen, keys)
        reg = chosen_ms / max(1e-9, min(lats))
        suite_regrets.append(reg)
        fb_tag = " [OOD->MINIMAX]" if used_fb else ""
        print(
            f"  {spec.name:24s} -> {chosen.kernel_id:22s} "
            f"(regret={reg:.3f}x, conf={conf:.2f}, overhead={ms:.3f} ms){fb_tag}"
        )

    med_ms = round(float(np.median(overheads)), 3)
    mean_reg = round(float(np.mean(suite_regrets)), 4)
    print(f"Adversarial Suite Mean Regret: {mean_reg}x | Median Dispatch Overhead: {med_ms} ms | OOD Fallbacks: {fallbacks}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "gpu_profile": args.gpu_profile,
                    "selected_model": eval_rep.model_name,
                    "model_comparison_regret": model_regrets,
                    "cv_accuracy": eval_rep.cv_accuracy,
                    "suite_mean_regret": mean_reg,
                    "median_dispatch_ms": med_ms,
                    "feature_importances": eval_rep.feature_importances,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
