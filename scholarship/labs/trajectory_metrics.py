#!/usr/bin/env python
"""Trajectory evaluation metrics for imitation learning and rollout analysis."""

from __future__ import annotations

import math
from collections.abc import Sequence


def action_mse(predicted: Sequence[Sequence[float]], target: Sequence[Sequence[float]]) -> float:
    """Compute mean squared error across a sequence of action vectors."""
    if not predicted or len(predicted) != len(target):
        raise ValueError("predicted and target must be non-empty sequences of equal length.")
    total_sq = 0.0
    total_dims = 0
    for pred_step, tgt_step in zip(predicted, target, strict=True):
        if len(pred_step) != len(tgt_step) or not pred_step:
            raise ValueError("Each action step must be non-empty and have matching dimensions.")
        for p, t in zip(pred_step, tgt_step, strict=True):
            diff = p - t
            total_sq += diff * diff
            total_dims += 1
    return total_sq / total_dims


def action_mae(predicted: Sequence[Sequence[float]], target: Sequence[Sequence[float]]) -> float:
    """Compute mean absolute error across a sequence of action vectors."""
    if not predicted or len(predicted) != len(target):
        raise ValueError("predicted and target must be non-empty sequences of equal length.")
    total_abs = 0.0
    total_dims = 0
    for pred_step, tgt_step in zip(predicted, target, strict=True):
        if len(pred_step) != len(tgt_step) or not pred_step:
            raise ValueError("Each action step must be non-empty and have matching dimensions.")
        for p, t in zip(pred_step, tgt_step, strict=True):
            total_abs += abs(p - t)
            total_dims += 1
    return total_abs / total_dims


def trajectory_smoothness(trajectory: Sequence[Sequence[float]]) -> float:
    """Compute mean L2 step-to-step velocity norm (lower indicates smoother motion)."""
    if len(trajectory) < 2:
        return 0.0
    step_norms: list[float] = []
    for prev_step, curr_step in zip(trajectory, trajectory[1:], strict=False):
        if len(prev_step) != len(curr_step):
            raise ValueError("All trajectory steps must have identical dimensionality.")
        sq_norm = sum((c - p) ** 2 for p, c in zip(prev_step, curr_step, strict=True))
        step_norms.append(math.sqrt(sq_norm))
    return sum(step_norms) / len(step_norms)


def summarize_rollouts(outcomes: Sequence[bool]) -> dict[str, float | int]:
    """Summarize rollout success rate from boolean episode outcomes."""
    if not outcomes:
        return {"episodes": 0, "successes": 0, "success_rate": 0.0}
    successes = sum(1 for ok in outcomes if ok)
    return {
        "episodes": len(outcomes),
        "successes": successes,
        "success_rate": successes / len(outcomes),
    }


def trajectory_jerk(trajectory: Sequence[Sequence[float]]) -> float:
    """Compute mean L2 discrete third-order difference (jerk) across a trajectory."""
    if len(trajectory) < 4:
        return 0.0
    for step in trajectory:
        if len(step) != len(trajectory[0]):
            raise ValueError("All trajectory steps must have identical dimensionality.")
    vel = [
        [c - p for p, c in zip(a, b, strict=True)]
        for a, b in zip(trajectory, trajectory[1:], strict=False)
    ]
    acc = [
        [c - p for p, c in zip(a, b, strict=True)]
        for a, b in zip(vel, vel[1:], strict=False)
    ]
    jerk_norms = [
        math.sqrt(sum((c - p) ** 2 for p, c in zip(a, b, strict=True)))
        for a, b in zip(acc, acc[1:], strict=False)
    ]
    return sum(jerk_norms) / len(jerk_norms)


def action_chunk_consistency(chunks: Sequence[Sequence[Sequence[float]]]) -> float:
    """Measure mean L2 boundary jump between consecutive action chunks."""
    if len(chunks) < 2:
        return 0.0
    jumps: list[float] = []
    for prev_chunk, next_chunk in zip(chunks, chunks[1:], strict=False):
        if not prev_chunk or not next_chunk:
            raise ValueError("Action chunks must be non-empty.")
        last_action = prev_chunk[-1]
        first_action = next_chunk[0]
        if len(last_action) != len(first_action):
            raise ValueError("Action chunks must have matching action dimensionality.")
        jumps.append(math.sqrt(sum((b - a) ** 2 for a, b in zip(last_action, first_action, strict=True))))
    return sum(jumps) / len(jumps)


def path_efficiency_ratio(trajectory: Sequence[Sequence[float]]) -> float:
    """Compute straight-line start-to-end distance divided by total arc length (in ``[0, 1]``)."""
    if len(trajectory) < 2:
        return 1.0
    arc_len = 0.0
    for prev_pt, curr_pt in zip(trajectory, trajectory[1:], strict=False):
        if len(prev_pt) != len(curr_pt):
            raise ValueError("All trajectory steps must have identical dimensionality.")
        arc_len += math.sqrt(sum((c - p) ** 2 for p, c in zip(prev_pt, curr_pt, strict=True)))
    if arc_len == 0.0:
        return 1.0
    straight = math.sqrt(sum((c - p) ** 2 for p, c in zip(trajectory[0], trajectory[-1], strict=True)))
    return min(1.0, straight / arc_len)


def goal_convergence_step(
    trajectory: Sequence[Sequence[float]],
    goal: Sequence[float],
    tolerance: float,
) -> int | None:
    """Return the earliest step index within ``tolerance`` (L2) of ``goal``, or ``None``."""
    if tolerance < 0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance}")
    for idx, point in enumerate(trajectory):
        if len(point) != len(goal):
            raise ValueError("Trajectory points and goal must have matching dimensionality.")
        dist = math.sqrt(sum((p - g) ** 2 for p, g in zip(point, goal, strict=True)))
        if dist <= tolerance:
            return idx
    return None


def dynamic_time_warping_distance(
    traj_a: Sequence[Sequence[float]],
    traj_b: Sequence[Sequence[float]],
) -> float:
    """Compute Dynamic Time Warping (DTW) L2 alignment distance between two trajectories."""
    if not traj_a or not traj_b:
        raise ValueError("Both trajectories must be non-empty.")
    dim = len(traj_a[0])
    if any(len(p) != dim for p in traj_a) or any(len(p) != dim for p in traj_b):
        raise ValueError("All trajectory points must share the same dimensionality.")
    n, m = len(traj_a), len(traj_b)
    dp = [[math.inf] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = math.sqrt(sum((a - b) ** 2 for a, b in zip(traj_a[i - 1], traj_b[j - 1], strict=True)))
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m]


def dimensionless_jerk_metric(trajectory: Sequence[Sequence[float]], dt: float = 1.0) -> float:
    """Compute a scale-normalized dimensionless jerk smoothness score (lower = smoother)."""
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if len(trajectory) < 4:
        return 0.0
    total_path = 0.0
    for a, b in zip(trajectory, trajectory[1:], strict=False):
        total_path += math.sqrt(sum((y - x) ** 2 for x, y in zip(a, b, strict=True)))
    if total_path == 0.0:
        return 0.0
    duration = (len(trajectory) - 1) * dt
    mean_jerk = trajectory_jerk(trajectory) / (dt**3)
    return (mean_jerk * (duration**3)) / total_path

