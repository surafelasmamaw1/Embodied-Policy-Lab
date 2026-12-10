#!/usr/bin/env python
"""Pure-Python kinematics and rotation helpers for robotics study."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Matrix3x3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def rotation_matrix_2d(theta_rad: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return a 2x2 counter-clockwise planar rotation matrix for ``theta_rad``."""
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    return ((c, -s), (s, c))


def euler_zyx_to_matrix(roll: float, pitch: float, yaw: float) -> Matrix3x3:
    """Convert ZYX Euler angles (radians) into a 3x3 rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def determinant_3x3(m: Matrix3x3) -> float:
    """Compute the determinant of a 3x3 matrix."""
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def lerp_joints(start: Sequence[float], end: Sequence[float], alpha: float) -> list[float]:
    """Linearly interpolate between two joint-angle vectors with ``alpha`` in ``[0, 1]``."""
    if len(start) != len(end):
        raise ValueError(f"Joint vectors must have equal length, got {len(start)} and {len(end)}.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
    return [s + alpha * (e - s) for s, e in zip(start, end, strict=True)]


def forward_kinematics_2link(
    theta1: float,
    theta2: float,
    l1: float = 1.0,
    l2: float = 1.0,
) -> tuple[float, float]:
    """Compute end-effector ``(x, y)`` position for a 2-link planar arm."""
    if l1 <= 0 or l2 <= 0:
        raise ValueError(f"Link lengths must be > 0, got l1={l1}, l2={l2}.")
    x = l1 * math.cos(theta1) + l2 * math.cos(theta1 + theta2)
    y = l1 * math.sin(theta1) + l2 * math.sin(theta1 + theta2)
    return (x, y)


def jacobian_2link(
    theta1: float,
    theta2: float,
    l1: float = 1.0,
    l2: float = 1.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute the 2x2 analytical Jacobian for a 2-link planar arm."""
    if l1 <= 0 or l2 <= 0:
        raise ValueError(f"Link lengths must be > 0, got l1={l1}, l2={l2}.")
    s1 = math.sin(theta1)
    c1 = math.cos(theta1)
    s12 = math.sin(theta1 + theta2)
    c12 = math.cos(theta1 + theta2)
    return (
        (-l1 * s1 - l2 * s12, -l2 * s12),
        (l1 * c1 + l2 * c12, l2 * c12),
    )


def cubic_hermite_interpolate(
    p0: Sequence[float],
    p1: Sequence[float],
    v0: Sequence[float],
    v1: Sequence[float],
    alpha: float,
) -> list[float]:
    """Interpolate a C1-smooth joint trajectory with endpoint positions and velocities."""
    if not (len(p0) == len(p1) == len(v0) == len(v1)):
        raise ValueError("All position and velocity vectors must have equal length.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
    t2 = alpha * alpha
    t3 = t2 * alpha
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + alpha
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    return [
        h00 * a + h10 * va + h01 * b + h11 * vb
        for a, b, va, vb in zip(p0, p1, v0, v1, strict=True)
    ]


def inverse_kinematics_2link(
    x: float,
    y: float,
    l1: float = 1.0,
    l2: float = 1.0,
    elbow_up: bool = False,
) -> tuple[float, float]:
    """Solve analytical 2-link planar inverse kinematics for ``(x, y)``."""
    if l1 <= 0 or l2 <= 0:
        raise ValueError(f"Link lengths must be > 0, got l1={l1}, l2={l2}.")
    dist_sq = x * x + y * y
    cos_q2 = (dist_sq - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if cos_q2 < -1.0 - 1e-9 or cos_q2 > 1.0 + 1e-9:
        raise ValueError(f"Target ({x}, {y}) is outside reachable workspace for l1={l1}, l2={l2}.")
    cos_q2 = max(-1.0, min(1.0, cos_q2))
    sin_q2 = math.sqrt(max(0.0, 1.0 - cos_q2 * cos_q2))
    if elbow_up:
        sin_q2 = -sin_q2
    q2 = math.atan2(sin_q2, cos_q2)
    k1 = l1 + l2 * cos_q2
    k2 = l2 * sin_q2
    q1 = math.atan2(y, x) - math.atan2(k2, k1)
    return (q1, q2)


def minimum_jerk_trajectory(
    start: Sequence[float],
    end: Sequence[float],
    num_steps: int,
) -> list[list[float]]:
    """Generate a 5th-order polynomial minimum-jerk trajectory between ``start`` and ``end``."""
    if len(start) != len(end):
        raise ValueError(f"Joint vectors must have equal length, got {len(start)} and {len(end)}.")
    if num_steps < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps}.")
    traj: list[list[float]] = []
    for i in range(num_steps):
        s = i / (num_steps - 1)
        poly = 10 * (s**3) - 15 * (s**4) + 6 * (s**5)
        traj.append([a + poly * (b - a) for a, b in zip(start, end, strict=True)])
    return traj


@dataclass(frozen=True)
class Quaternion:
    """Unit quaternion ``(w, x, y, z)`` for 3D orientation and SLERP interpolation."""

    w: float
    x: float
    y: float
    z: float

    def normalized(self) -> Quaternion:
        """Return a unit-length quaternion."""
        norm = math.sqrt(self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z)
        if norm == 0.0:
            raise ValueError("Cannot normalize a zero-length quaternion.")
        return Quaternion(self.w / norm, self.x / norm, self.y / norm, self.z / norm)

    def to_rotation_matrix(self) -> Matrix3x3:
        """Convert this quaternion to a 3x3 rotation matrix."""
        q = self.normalized()
        w, x, y, z = q.w, q.x, q.y, q.z
        return (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        )

    @staticmethod
    def slerp(q0: Quaternion, q1: Quaternion, alpha: float) -> Quaternion:
        """Spherical linear interpolation between ``q0`` and ``q1`` for ``alpha`` in ``[0, 1]``."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        a = q0.normalized()
        b = q1.normalized()
        dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z
        if dot < 0.0:
            b = Quaternion(-b.w, -b.x, -b.y, -b.z)
            dot = -dot
        if dot > 0.9995:
            return Quaternion(
                a.w + alpha * (b.w - a.w),
                a.x + alpha * (b.x - a.x),
                a.y + alpha * (b.y - a.y),
                a.z + alpha * (b.z - a.z),
            ).normalized()
        theta_0 = math.acos(max(-1.0, min(1.0, dot)))
        sin_theta_0 = math.sin(theta_0)
        theta = theta_0 * alpha
        s0 = math.sin(theta_0 - theta) / sin_theta_0
        s1 = math.sin(theta) / sin_theta_0
        return Quaternion(
            s0 * a.w + s1 * b.w,
            s0 * a.x + s1 * b.x,
            s0 * a.y + s1 * b.y,
            s0 * a.z + s1 * b.z,
        ).normalized()


def forward_kinematics_3link(
    theta1: float,
    theta2: float,
    theta3: float,
    l1: float = 1.0,
    l2: float = 1.0,
    l3: float = 1.0,
) -> tuple[float, float, float]:
    """Compute planar ``(x, y, phi)`` end-effector pose for a 3-link arm."""
    if l1 <= 0 or l2 <= 0 or l3 <= 0:
        raise ValueError("All link lengths must be > 0.")
    a1 = theta1
    a12 = theta1 + theta2
    a123 = a12 + theta3
    x = l1 * math.cos(a1) + l2 * math.cos(a12) + l3 * math.cos(a123)
    y = l1 * math.sin(a1) + l2 * math.sin(a12) + l3 * math.sin(a123)
    return (x, y, a123)


def jacobian_3link(
    theta1: float,
    theta2: float,
    theta3: float,
    l1: float = 1.0,
    l2: float = 1.0,
    l3: float = 1.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Compute the 3x3 planar Jacobian for ``(x, y, phi)``."""
    if l1 <= 0 or l2 <= 0 or l3 <= 0:
        raise ValueError("All link lengths must be > 0.")
    a1 = theta1
    a12 = theta1 + theta2
    a123 = a12 + theta3
    j13 = -l3 * math.sin(a123)
    j12 = -l2 * math.sin(a12) + j13
    j11 = -l1 * math.sin(a1) + j12
    j23 = l3 * math.cos(a123)
    j22 = l2 * math.cos(a12) + j23
    j21 = l1 * math.cos(a1) + j22
    return (
        (j11, j12, j13),
        (j21, j22, j23),
        (1.0, 1.0, 1.0),
    )


def trapezoidal_velocity_profile(
    start: float,
    end: float,
    max_vel: float,
    max_acc: float,
    dt: float,
) -> list[float]:
    """Generate a 1D time-optimal trapezoidal (or triangular) velocity-profile position sequence."""
    if max_vel <= 0 or max_acc <= 0 or dt <= 0:
        raise ValueError("max_vel, max_acc, and dt must all be > 0.")
    dist = end - start
    if dist == 0.0:
        return [float(start)]
    sign = 1.0 if dist > 0 else -1.0
    d = abs(dist)
    t_acc = max_vel / max_acc
    d_acc = 0.5 * max_acc * t_acc * t_acc
    if 2.0 * d_acc >= d:
        # Triangular profile
        t_acc = math.sqrt(d / max_acc)
        total_t = 2.0 * t_acc
        t_cruise = 0.0
        v_peak = max_acc * t_acc
    else:
        t_cruise = (d - 2.0 * d_acc) / max_vel
        total_t = 2.0 * t_acc + t_cruise
        v_peak = max_vel

    n_steps = max(2, int(math.ceil(total_t / dt)) + 1)
    positions: list[float] = []
    for i in range(n_steps):
        t = min(total_t, i * dt)
        if t <= t_acc:
            s = 0.5 * max_acc * t * t
        elif t <= t_acc + t_cruise:
            s = 0.5 * max_acc * t_acc * t_acc + v_peak * (t - t_acc)
        else:
            t_dec = total_t - t
            s = d - 0.5 * max_acc * t_dec * t_dec
        positions.append(start + sign * s)
    positions[-1] = float(end)
    return positions

