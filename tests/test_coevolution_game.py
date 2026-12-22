import unittest
import numpy as np

from coevolution.coevolution_loop import (
    AdversarialCoEvolutionEngine,
    compute_pareto_frontier,
    solve_zero_sum_nash_fictitious_play,
)
from coevolution.config import CoEvolutionConfig


class TestCoEvolutionGame(unittest.TestCase):
    def test_nash_solver_converges_on_known_zero_sum_game(self) -> None:
        # Matching-pennies-like symmetric regret matrix: mixed Nash value should be ~1.5
        R = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
        p, q, val = solve_zero_sum_nash_fictitious_play(R, iterations=500)
        self.assertAlmostEqual(float(p[0]), 0.5, delta=0.05)
        self.assertAlmostEqual(float(q[0]), 0.5, delta=0.05)
        self.assertAlmostEqual(val, 1.5, delta=0.05)

    def test_pareto_frontier_prunes_strictly_dominated_kernel(self) -> None:
        R = np.array(
            [
                [1.0, 2.0, 1.5],  # Pareto optimal
                [1.8, 1.0, 1.4],  # Pareto optimal
                [1.5, 2.5, 2.0],  # Strictly dominated by row 0
            ],
            dtype=np.float64,
        )
        frontier = compute_pareto_frontier(R)
        self.assertEqual(frontier, [0, 1])

    def test_end_to_end_coevolution_runs_and_beats_naive_baseline(self) -> None:
        cfg = CoEvolutionConfig(rounds=3, num_rows=6000, gpu_profile="a100", seed=7)
        engine = AdversarialCoEvolutionEngine(cfg=cfg)
        report = engine.run()

        self.assertEqual(len(report.history), 3)
        self.assertGreaterEqual(len(report.kernels), 7)
        self.assertGreaterEqual(len(report.pareto_kernel_ids), 2)

        # Minimax evolved kernel must have strictly lower worst-case regret than naive Fibonacci global hash
        fib_idx = next(i for i, k in enumerate(report.kernels) if k.kernel_id == "k_global_fib_v0")
        fib_worst = float(report.regret_matrix[fib_idx].max())
        self.assertLess(report.minimax_worst_regret, fib_worst)
        self.assertLessEqual(report.nash_expected_regret, report.minimax_worst_regret + 0.05)


if __name__ == "__main__":
    unittest.main()
