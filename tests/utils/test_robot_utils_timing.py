#!/usr/bin/env python

import importlib.util
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "robot_utils_standalone", ROOT / "src" / "lerobot" / "utils" / "robot_utils.py"
)
robot_utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(robot_utils)


class RobotUtilsTimingTests(unittest.TestCase):
    def test_precise_sleep_validation(self) -> None:
        robot_utils.precise_sleep(0)
        robot_utils.precise_sleep(-0.5)
        with self.assertRaises(ValueError):
            robot_utils.precise_sleep(0.01, spin_threshold=-1.0)
        with self.assertRaises(ValueError):
            robot_utils.precise_sleep(0.01, sleep_margin=-1.0)

    def test_rate_limit_sleep_validation_and_elapsed(self) -> None:
        with self.assertRaises(ValueError):
            robot_utils.rate_limit_sleep(time.perf_counter(), 0.0)
        with self.assertRaises(ValueError):
            robot_utils.rate_limit_sleep(time.perf_counter(), -30.0)

        start = time.perf_counter()
        elapsed = robot_utils.rate_limit_sleep(start, target_fps=100.0)
        self.assertGreaterEqual(elapsed, 0.008)

    def test_control_loop_profiler(self) -> None:
        profiler = robot_utils.ControlLoopProfiler()
        self.assertEqual(profiler.summary()["count"], 0)
        with self.assertRaises(ValueError):
            profiler.record(-0.01)
        for dt in [0.02, 0.04, 0.02, 0.02]:
            profiler.record(dt)
        stats = profiler.summary()
        self.assertEqual(stats["count"], 4)
        self.assertAlmostEqual(stats["mean_s"], 0.025)
        self.assertAlmostEqual(stats["min_s"], 0.02)
        self.assertAlmostEqual(stats["max_s"], 0.04)
        self.assertAlmostEqual(stats["achieved_fps"], 40.0)
        profiler.reset()
        self.assertEqual(profiler.summary()["count"], 0)

    def test_control_loop_budget_monitor(self) -> None:
        mon = robot_utils.ControlLoopBudgetMonitor(target_fps=50.0)  # 0.02s budget
        self.assertTrue(mon.record_tick(0.015))
        self.assertFalse(mon.record_tick(0.030))
        self.assertEqual(mon.total_ticks, 2)
        self.assertEqual(mon.missed_ticks, 1)
        self.assertAlmostEqual(mon.miss_rate(), 0.5)
        self.assertAlmostEqual(mon.max_overrun_seconds, 0.01)

    def test_rate_limiter_gate(self) -> None:
        gate = robot_utils.RateLimiter(interval_seconds=1.0)
        self.assertTrue(gate.should_run(now=0.0))
        self.assertFalse(gate.should_run(now=0.5))
        self.assertTrue(gate.should_run(now=1.0))
        gate.reset()
        self.assertTrue(gate.should_run(now=1.1))


if __name__ == "__main__":
    unittest.main()

