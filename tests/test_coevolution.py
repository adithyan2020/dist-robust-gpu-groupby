import unittest
import numpy as np

from coevolution.coevolution_loop import AdversarialCoEvolutionEngine
from coevolution.dispatcher import MLRuntimeDispatcher
from coevolution.distributions import (
    DistributionSpec,
    extract_distribution_sketch,
    generate_workload,
)
from coevolution.oracle import BitExactCPUOracle


class TestDistRobustGroupBy(unittest.TestCase):
    def test_bit_exact_cpu_oracle_matches_numpy(self) -> None:
        spec = DistributionSpec("zipf_test", "zipf", cardinality=512, skew_param=1.8, seed=7)
        keys, vals = generate_workload(spec, num_rows=10000)

        cpp_oracle = BitExactCPUOracle()
        py_oracle = BitExactCPUOracle(lib_path="/nonexistent/path.so")

        res_cpp = cpp_oracle.compute(keys, vals)
        res_py = py_oracle.compute(keys, vals)
        self.assertTrue(cpp_oracle.verify(res_cpp, res_py))
        self.assertEqual(int(res_cpp.counts.sum()), 10000)
        self.assertEqual(int(res_cpp.sums.sum()), int(vals.sum()))

    def test_distribution_sketches_separate_adversarial_regimes(self) -> None:
        k_uni, _ = generate_workload(DistributionSpec("u", "uniform", 16384), num_rows=10000)
        k_hot, _ = generate_workload(DistributionSpec("h", "heavy_hitter", 16384, skew_param=0.85), num_rows=10000)
        k_col, _ = generate_workload(DistributionSpec("c", "hash_collision", 4096, stride=256), num_rows=10000)

        sk_uni = extract_distribution_sketch(k_uni)
        sk_hot = extract_distribution_sketch(k_hot)
        sk_col = extract_distribution_sketch(k_col)

        self.assertGreater(sk_hot["top4_mass"], sk_uni["top4_mass"] + 0.5)
        self.assertGreater(sk_col["lowbit_collision_risk"], 0.9)

    def test_coevolution_and_ml_dispatcher(self) -> None:
        engine = AdversarialCoEvolutionEngine()
        report = engine.run(rounds=2, num_rows=4000)
        self.assertGreaterEqual(len(report.kernels), 4)
        self.assertGreaterEqual(report.minimax_worst_regret, 1.0)

        dispatcher = MLRuntimeDispatcher()
        X, y = dispatcher.build_training_dataset(num_workloads=36, num_rows=4000)
        acc = dispatcher.fit(X, y)
        self.assertGreaterEqual(acc, 0.80)

        k_hot, _ = generate_workload(DistributionSpec("h", "heavy_hitter", 8192, skew_param=0.85), num_rows=4000)
        chosen, overhead_ms = dispatcher.dispatch(k_hot)
        self.assertIn(chosen.family, {"heavy_hitter_hybrid", "shared_privatized", "warp_sort_reduce", "global_hash"})
        self.assertGreater(overhead_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
