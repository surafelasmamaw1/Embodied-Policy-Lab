#!/usr/bin/env python

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "pid_controller_standalone", ROOT / "src" / "lerobot" / "utils" / "pid_controller.py"
)
pid_mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pid_mod)


class PIDControllerTests(unittest.TestCase):
    def test_pid_step_clamping_and_reset(self) -> None:
        pid = pid_mod.PIDController(kp=2.0, ki=1.0, kd=0.5, output_limits=(-5.0, 5.0), integral_limits=(-2.0, 2.0))
        u1 = pid.step(setpoint=10.0, measurement=0.0, dt=0.1)
        self.assertEqual(u1, 5.0)  # clamped
        pid.reset()
        u2 = pid.step(setpoint=1.0, measurement=0.0, dt=0.5)
        # P=2.0, I=0.5, D=0.0 -> 2.5
        self.assertAlmostEqual(u2, 2.5)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            pid_mod.PIDController(kp=1.0, output_limits=(1.0, -1.0))
        pid = pid_mod.PIDController(kp=1.0)
        with self.assertRaises(ValueError):
            pid.step(1.0, 0.0, dt=0.0)


if __name__ == "__main__":
    unittest.main()
