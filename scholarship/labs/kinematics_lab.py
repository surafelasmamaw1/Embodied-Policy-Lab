#!/usr/bin/env python
"""Pure-Python kinematics and rotation helpers for robotics study."""

from __future__ import annotations

import math
from collections.abc import Sequence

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
