#!/usr/bin/env python

import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "kinematics_lab", ROOT / "scholarship" / "labs" / "kinematics_lab.py"
)
kin = importlib.util.module_from_spec(SPEC)
sys.modules["kinematics_lab"] = kin
SPEC.loader.exec_module(kin)


class KinematicsLabTests(unittest.TestCase):
    def test_rotation_matrix_2d(self) -> None:
        r90 = kin.rotation_matrix_2d(math.pi / 2)
        self.assertAlmostEqual(r90[0][0], 0.0, places=7)
        self.assertAlmostEqual(r90[0][1], -1.0, places=7)
        self.assertAlmostEqual(r90[1][0], 1.0, places=7)
        self.assertAlmostEqual(r90[1][1], 0.0, places=7)

    def test_euler_zyx_matrix_is_special_orthogonal(self) -> None:
        m = kin.euler_zyx_to_matrix(0.3, -0.4, 1.1)
        self.assertAlmostEqual(kin.determinant_3x3(m), 1.0, places=7)

    def test_lerp_joints(self) -> None:
        self.assertEqual(kin.lerp_joints([0.0, 10.0], [2.0, 20.0], 0.5), [1.0, 15.0])
        with self.assertRaises(ValueError):
            kin.lerp_joints([0.0], [1.0, 2.0], 0.5)
        with self.assertRaises(ValueError):
            kin.lerp_joints([0.0], [1.0], 1.5)

    def test_2link_fk_and_jacobian(self) -> None:
        x, y = kin.forward_kinematics_2link(0.0, math.pi / 2, l1=1.0, l2=1.0)
        self.assertAlmostEqual(x, 1.0, places=7)
        self.assertAlmostEqual(y, 1.0, places=7)
        j = kin.jacobian_2link(0.0, 0.0, l1=1.0, l2=1.0)
        # Singular configuration: det(J) == 0 when arm is fully extended.
        det = j[0][0] * j[1][1] - j[0][1] * j[1][0]
        self.assertAlmostEqual(det, 0.0, places=7)

    def test_cubic_hermite_interpolate(self) -> None:
        self.assertEqual(kin.cubic_hermite_interpolate([0.0], [2.0], [0.0], [0.0], 0.0), [0.0])
        self.assertEqual(kin.cubic_hermite_interpolate([0.0], [2.0], [0.0], [0.0], 1.0), [2.0])
        self.assertAlmostEqual(kin.cubic_hermite_interpolate([0.0], [2.0], [0.0], [0.0], 0.5)[0], 1.0)

    def test_inverse_kinematics_2link_roundtrip(self) -> None:
        q1, q2 = kin.inverse_kinematics_2link(1.2, 0.8, l1=1.0, l2=1.0, elbow_up=False)
        rx, ry = kin.forward_kinematics_2link(q1, q2, l1=1.0, l2=1.0)
        self.assertAlmostEqual(rx, 1.2, places=6)
        self.assertAlmostEqual(ry, 0.8, places=6)
        with self.assertRaises(ValueError):
            kin.inverse_kinematics_2link(3.0, 0.0, l1=1.0, l2=1.0)

    def test_minimum_jerk_trajectory(self) -> None:
        traj = kin.minimum_jerk_trajectory([0.0, 1.0], [2.0, 5.0], num_steps=5)
        self.assertEqual(len(traj), 5)
        self.assertEqual(traj[0], [0.0, 1.0])
        self.assertEqual(traj[-1], [2.0, 5.0])
        self.assertAlmostEqual(traj[2][0], 1.0, places=6)
        with self.assertRaises(ValueError):
            kin.minimum_jerk_trajectory([0.0], [1.0], num_steps=1)

    def test_quaternion_and_slerp(self) -> None:
        q0 = kin.Quaternion(1.0, 0.0, 0.0, 0.0)
        q1 = kin.Quaternion(math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))
        mid = kin.Quaternion.slerp(q0, q1, 0.5)
        mat = mid.to_rotation_matrix()
        self.assertAlmostEqual(kin.determinant_3x3(mat), 1.0, places=6)
        self.assertAlmostEqual(mid.w, math.cos(math.pi / 8), places=6)

    def test_3link_fk_jacobian_and_trapezoidal_profile(self) -> None:
        x, y, phi = kin.forward_kinematics_3link(0.0, 0.0, 0.0, l1=1.0, l2=1.0, l3=1.0)
        self.assertAlmostEqual(x, 3.0, places=7)
        self.assertAlmostEqual(y, 0.0, places=7)
        self.assertAlmostEqual(phi, 0.0, places=7)
        jac = kin.jacobian_3link(0.0, 0.0, 0.0)
        self.assertEqual(jac[2], (1.0, 1.0, 1.0))

        prof = kin.trapezoidal_velocity_profile(0.0, 2.0, max_vel=1.0, max_acc=2.0, dt=0.1)
        self.assertEqual(prof[0], 0.0)
        self.assertEqual(prof[-1], 2.0)
        self.assertTrue(all(b >= a for a, b in zip(prof, prof[1:], strict=False)))


if __name__ == "__main__":
    unittest.main()

