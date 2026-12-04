#!/usr/bin/env python

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "safety_limiter_standalone", ROOT / "src" / "lerobot" / "utils" / "safety_limiter.py"
)
sl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sl)


class SafetyLimiterTests(unittest.TestCase):
    def test_bounds_and_delta_clamping(self) -> None:
        limiter = sl.ActionSafetyLimiter(bounds={"j1": (-1.0, 1.0)}, max_delta=0.25)
        self.assertEqual(limiter.clamp({"j1": 0.5, "j2": 3.0}), {"j1": 0.5, "j2": 3.0})
        # Next step tries to jump to 1.5 -> limited to 0.75, then bounded.
        self.assertEqual(limiter.clamp({"j1": 1.5, "j2": 0.0}), {"j1": 0.75, "j2": 2.75})
        limiter.reset()
        self.assertEqual(limiter.clamp({"j1": -2.0}), {"j1": -1.0})

    def test_invalid_config_raises(self) -> None:
        with self.assertRaises(ValueError):
            sl.ActionSafetyLimiter(max_delta=0.0)
        with self.assertRaises(ValueError):
            sl.ActionSafetyLimiter(bounds={"j1": (1.0, -1.0)})


if __name__ == "__main__":
    unittest.main()
