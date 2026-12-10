#!/usr/bin/env python

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "trajectory_metrics", ROOT / "scholarship" / "labs" / "trajectory_metrics.py"
)
tm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tm)


class TrajectoryMetricsTests(unittest.TestCase):
    def test_action_mse_and_mae(self) -> None:
        pred = [[1.0, 2.0], [3.0, 4.0]]
        tgt = [[1.0, 0.0], [1.0, 4.0]]
        # diffs: [0, 2], [2, 0] -> sq mean = 8/4 = 2.0, abs mean = 4/4 = 1.0
        self.assertAlmostEqual(tm.action_mse(pred, tgt), 2.0)
        self.assertAlmostEqual(tm.action_mae(pred, tgt), 1.0)

    def test_trajectory_smoothness(self) -> None:
        self.assertEqual(tm.trajectory_smoothness([[0.0, 0.0]]), 0.0)
        self.assertAlmostEqual(tm.trajectory_smoothness([[0.0, 0.0], [3.0, 4.0]]), 5.0)

    def test_summarize_rollouts(self) -> None:
        self.assertEqual(tm.summarize_rollouts([]), {"episodes": 0, "successes": 0, "success_rate": 0.0})
        summary = tm.summarize_rollouts([True, False, True, True])
        self.assertEqual(summary["episodes"], 4)
        self.assertEqual(summary["successes"], 3)
        self.assertAlmostEqual(summary["success_rate"], 0.75)

    def test_trajectory_jerk_and_chunk_consistency(self) -> None:
        # Constant-velocity trajectory has zero jerk.
        linear = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
        self.assertAlmostEqual(tm.trajectory_jerk(linear), 0.0)
        self.assertEqual(tm.trajectory_jerk([[0.0], [1.0]]), 0.0)

        chunks = [[[0.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [2.0, 0.0]], [[4.0, 0.0], [5.0, 0.0]]]
        # Jumps: |[1,0]-[1,0]|=0.0, |[2,0]-[4,0]|=2.0 -> mean 1.0
        self.assertAlmostEqual(tm.action_chunk_consistency(chunks), 1.0)

    def test_path_efficiency_and_goal_convergence(self) -> None:
        straight = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
        self.assertAlmostEqual(tm.path_efficiency_ratio(straight), 1.0)
        detour = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]
        self.assertLess(tm.path_efficiency_ratio(detour), 1.0)
        self.assertEqual(tm.goal_convergence_step(detour, [2.0, 0.0], tolerance=0.1), 2)
        self.assertIsNone(tm.goal_convergence_step(detour, [5.0, 5.0], tolerance=0.1))

    def test_dtw_and_dimensionless_jerk(self) -> None:
        a = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
        b = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [2.0, 0.0]]
        self.assertAlmostEqual(tm.dynamic_time_warping_distance(a, a), 0.0)
        self.assertGreaterEqual(tm.dynamic_time_warping_distance(a, b), 0.0)
        linear = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
        self.assertAlmostEqual(tm.dimensionless_jerk_metric(linear, dt=0.1), 0.0)


if __name__ == "__main__":
    unittest.main()

