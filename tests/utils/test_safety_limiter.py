#!/usr/bin/env python

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UTILS_DIR = ROOT / "src" / "lerobot" / "utils"

lerobot_pkg = types.ModuleType("lerobot")
lerobot_utils_pkg = types.ModuleType("lerobot.utils")
lerobot_utils_pkg.__path__ = [str(UTILS_DIR)]
sys.modules.setdefault("lerobot", lerobot_pkg)
sys.modules.setdefault("lerobot.utils", lerobot_utils_pkg)

err_spec = importlib.util.spec_from_file_location("lerobot.utils.errors", UTILS_DIR / "errors.py")
err_mod = importlib.util.module_from_spec(err_spec)
sys.modules["lerobot.utils.errors"] = err_mod
err_spec.loader.exec_module(err_mod)

SPEC = importlib.util.spec_from_file_location(
    "lerobot.utils.safety_limiter", UTILS_DIR / "safety_limiter.py"
)
sl = importlib.util.module_from_spec(SPEC)
sys.modules["lerobot.utils.safety_limiter"] = sl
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

    def test_action_watchdog(self) -> None:
        wd = sl.ActionWatchdog(timeout_seconds=0.2)
        self.assertFalse(wd.is_expired(now=1.0))
        wd.mark_updated(now=1.0)
        self.assertFalse(wd.is_expired(now=1.15))
        wd.require_fresh(now=1.15)
        self.assertTrue(wd.is_expired(now=1.25))
        with self.assertRaises(err_mod.DeviceTimeoutError):
            wd.require_fresh(now=1.25)
        wd.reset()
        self.assertFalse(wd.is_expired(now=10.0))

    def test_velocity_acceleration_limiter(self) -> None:
        lim = sl.VelocityAccelerationLimiter(max_velocity=2.0, max_acceleration=4.0)
        self.assertEqual(lim.step([0.0], dt=0.1), [0.0])
        # Max dv in 0.1s is 0.4 -> max pos = 0.0 + 0.4 * 0.1 = 0.04
        out = lim.step([10.0], dt=0.1)
        self.assertAlmostEqual(out[0], 0.04, places=6)
        lim.reset()
        self.assertEqual(lim.step([5.0], dt=0.1), [5.0])


if __name__ == "__main__":
    unittest.main()

