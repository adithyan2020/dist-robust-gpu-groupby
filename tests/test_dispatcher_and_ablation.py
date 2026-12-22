import unittest

from coevolution.dispatcher import MLRuntimeDispatcher
from coevolution.distributions import DistributionSpec, generate_workload
from coevolution.hardware_model import GPUGroupByCostModel
from coevolution.kernel_mutator import LLMKernelMutator


class TestMLDispatcherAndAblation(unittest.TestCase):
    def test_ml_dispatcher_achieves_low_regret_and_ood_fallback(self) -> None:
        cm = GPUGroupByCostModel("a100")
        kernels = LLMKernelMutator(cost_model=cm).seed_population()
        dispatcher = MLRuntimeDispatcher(
            kernels=kernels,
            cost_model=cm,
            minimax_kernel_id="k_hybrid_h4_v0",
            ood_threshold=0.45,
        )
        X, y, lat_table = dispatcher.build_training_dataset(num_workloads=72, num_rows=5000)
        report, model_regrets = dispatcher.fit_and_select_best(X, y, lat_table)

        self.assertEqual(len(model_regrets), 3)
        self.assertLess(report.mean_latency_regret, 1.15)
        self.assertGreater(report.cv_accuracy, 0.70)

        # Verify runtime dispatch latency & OOD fallback behavior
        k_hot, _ = generate_workload(DistributionSpec("h", "heavy_hitter", 16384, skew_param=0.88), num_rows=6000)
        chosen, conf, ms, _ = dispatcher.dispatch(k_hot)
        self.assertIn(chosen.family, {"heavy_hitter_hybrid", "shared_privatized", "warp_agg_hash", "warp_sort_reduce", "partitioned_radix", "global_hash"})
        self.assertGreater(conf, 0.0)
        self.assertLess(ms, 25.0)

        # Force high OOD threshold to verify fallback triggers cleanly to minimax kernel
        dispatcher.ood_threshold = 0.9999
        fb_kernel, _, _, used_fb = dispatcher.dispatch(k_hot, enable_ood_fallback=True)
        self.assertTrue(used_fb)
        self.assertEqual(fb_kernel.kernel_id, "k_hybrid_h4_v0")


if __name__ == "__main__":
    unittest.main()
