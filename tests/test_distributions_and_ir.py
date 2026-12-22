import unittest
from pathlib import Path

from coevolution.distributions import (
    DistributionSpec,
    SKETCH_FEATURES,
    default_adversarial_suite,
    estimate_top_k_hot_keys,
    extract_distribution_sketch,
    generate_workload,
)
from coevolution.ir_analyzer import StaticKernelAnalyzer


class TestDistributionsAndStaticIR(unittest.TestCase):
    def test_all_nine_adversarial_families_generate_valid_sketches(self) -> None:
        suite = default_adversarial_suite()
        self.assertGreaterEqual(len(suite), 9)
        for spec in suite:
            keys, vals = generate_workload(spec, num_rows=4096)
            self.assertEqual(len(keys), 4096)
            self.assertEqual(len(vals), 4096)
            sk = extract_distribution_sketch(keys)
            self.assertEqual(set(sk.keys()), set(SKETCH_FEATURES))

    def test_sketch_separates_heavy_hitters_collisions_and_runs(self) -> None:
        k_uni, _ = generate_workload(DistributionSpec("u", "uniform", 32768), num_rows=8192)
        k_hot, _ = generate_workload(DistributionSpec("h", "heavy_hitter", 16384, skew_param=0.85), num_rows=8192)
        k_col, _ = generate_workload(DistributionSpec("c", "bitmask_collision", 4096), num_rows=8192)
        k_run, _ = generate_workload(DistributionSpec("r", "clustered", 256, cluster_blocks=2), num_rows=8192)

        sk_uni = extract_distribution_sketch(k_uni)
        sk_hot = extract_distribution_sketch(k_hot)
        sk_col = extract_distribution_sketch(k_col)
        sk_run = extract_distribution_sketch(k_run)

        self.assertGreater(sk_hot["top4_mass"], sk_uni["top4_mass"] + 0.50)
        self.assertGreater(sk_col["lowbit_collision_risk"], 0.95)
        self.assertGreater(sk_run["run_ratio"], 0.70)

        hot_keys = estimate_top_k_hot_keys(k_hot, k=4)
        self.assertTrue(set(hot_keys.tolist()).issubset({0, 1, 2, 3}))

    def test_static_cuda_ir_analyzer_validates_all_six_kernels(self) -> None:
        root = Path(__file__).resolve().parents[1] / "kernels" / "src"
        cu_files = sorted(root.glob("*.cu"))
        self.assertEqual(len(cu_files), 6)
        analyzer = StaticKernelAnalyzer()
        for f in cu_files:
            diag = analyzer.analyze_file(f)
            self.assertEqual(diag.safety_issues, [], f"Safety issue in {f.name}: {diag.safety_issues}")
            self.assertGreater(diag.lines_of_code, 15)


if __name__ == "__main__":
    unittest.main()
