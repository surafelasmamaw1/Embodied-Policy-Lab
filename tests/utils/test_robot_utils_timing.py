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


if __name__ == "__main__":
    unittest.main()
