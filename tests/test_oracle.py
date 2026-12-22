import unittest
import numpy as np

from coevolution.distributions import DistributionSpec, generate_workload
from coevolution.oracle import BitExactCPUOracle, GroupByResult


class TestBitExactCPUOracle(unittest.TestCase):
    def test_cpp_oracle_matches_numpy_on_sum_count_min_max(self) -> None:
        spec = DistributionSpec("zipf_oracle", "zipf", cardinality=512, skew_param=1.85, seed=7)
        keys, vals = generate_workload(spec, num_rows=12_000)

        cpp_oracle = BitExactCPUOracle()
        py_oracle = BitExactCPUOracle(lib_path="/nonexistent/missing.so")
        self.assertTrue(cpp_oracle.using_cpp_backend, "Expected compiled C++17 libcpu_oracle.so to load")

        res_cpp = cpp_oracle.compute(keys, vals, include_minmax=True)
        res_py = py_oracle.compute(keys, vals, include_minmax=True)
        ver = cpp_oracle.verify(res_cpp, res_py)
        self.assertTrue(ver.exact_match, ver.first_mismatch_detail)
        self.assertEqual(int(res_cpp.counts.sum()), 12_000)
        self.assertEqual(int(res_cpp.sums.sum()), int(vals.sum()))

    def test_neumaier_compensated_float64_oracle_handles_cancellation(self) -> None:
        # Classic catastrophic cancellation stress test: 1e16 + 1.0 + 1.0 - 1e16 == 2.0
        keys = np.array([1, 1, 1, 1, 2, 2], dtype=np.int64)
        vals = np.array([1e16, 1.0, 1.0, -1e16, 3.5, 4.5], dtype=np.float64)
        oracle = BitExactCPUOracle()
        res = oracle.compute_float64_compensated(keys, vals)
        self.assertEqual(res.keys.tolist(), [1, 2])
        self.assertAlmostEqual(float(res.sums[0]), 2.0, places=9)
        self.assertAlmostEqual(float(res.sums[1]), 8.0, places=9)

    def test_verifier_detects_single_bit_sum_corruption(self) -> None:
        oracle = BitExactCPUOracle()
        ref = GroupByResult(
            keys=np.array([10, 20], dtype=np.int64),
            sums=np.array([100, 200], dtype=np.int64),
            counts=np.array([2, 3], dtype=np.uint64),
        )
        corrupted = GroupByResult(
            keys=ref.keys.copy(),
            sums=np.array([100, 201], dtype=np.int64),
            counts=ref.counts.copy(),
        )
        rep = oracle.verify(corrupted, ref)
        self.assertFalse(rep.exact_match)
        self.assertIn("Sum mismatch", rep.first_mismatch_detail)


if __name__ == "__main__":
    unittest.main()
