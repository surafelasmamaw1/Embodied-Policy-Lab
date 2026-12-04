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
