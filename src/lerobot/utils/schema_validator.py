#!/usr/bin/env python
"""Validation helpers for recorded robotics trajectory schemas and numeric integrity."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


class TrajectorySchemaValidator:
    """Validates recorded trajectory steps for dimension consistency, finiteness, and monotonic time."""

    def __init__(self, expected_action_dim: int, expected_state_dim: int | None = None) -> None:
        if expected_action_dim < 1:
            raise ValueError(f"expected_action_dim must be >= 1, got {expected_action_dim}")
        if expected_state_dim is not None and expected_state_dim < 1:
            raise ValueError(f"expected_state_dim must be >= 1, got {expected_state_dim}")
        self.expected_action_dim = expected_action_dim
        self.expected_state_dim = expected_state_dim

    @staticmethod
    def _validate_finite_vector(vec: Sequence[float], label: str, expected_dim: int) -> None:
        if len(vec) != expected_dim:
            raise ValueError(f"{label} expected dim {expected_dim}, got {len(vec)}.")
        for idx, val in enumerate(vec):
            if not math.isfinite(float(val)):
                raise ValueError(f"{label}[{idx}] is not finite: {val!r}")

    def validate_episode(self, steps: Sequence[Mapping[str, Any]]) -> None:
        """Validate a sequence of step mappings containing ``action`` and optional ``state``/``timestamp``."""
        if not steps:
            raise ValueError("Episode must contain at least one step.")
        prev_ts: float | None = None
        for step_idx, step in enumerate(steps):
            if "action" not in step:
                raise KeyError(f"Step {step_idx} is missing required 'action' key.")
            self._validate_finite_vector(step["action"], f"step[{step_idx}].action", self.expected_action_dim)

            if self.expected_state_dim is not None:
                if "state" not in step:
                    raise KeyError(f"Step {step_idx} is missing required 'state' key.")
                self._validate_finite_vector(step["state"], f"step[{step_idx}].state", self.expected_state_dim)

            if "timestamp" in step and step["timestamp"] is not None:
                ts = float(step["timestamp"])
                if not math.isfinite(ts):
                    raise ValueError(f"step[{step_idx}].timestamp is not finite: {ts!r}")
                if prev_ts is not None and ts < prev_ts:
                    raise ValueError(f"Timestamps must be non-decreasing: {prev_ts} -> {ts} at step {step_idx}.")
                prev_ts = ts


class EpisodeStatisticsAggregator:
    """Computes per-dimension min, max, mean, and std across validated action/state vectors."""

    def __init__(self) -> None:
        self._count = 0
        self._dim: int | None = None
        self._mins: list[float] = []
        self._maxs: list[float] = []
        self._means: list[float] = []
        self._m2: list[float] = []

    def update(self, vector: Sequence[float]) -> None:
        """Update running Welford statistics with a single observation or action vector."""
        if not vector:
            raise ValueError("vector must be non-empty.")
        vals = [float(v) for v in vector]
        if self._dim is None:
            self._dim = len(vals)
            self._mins = list(vals)
            self._maxs = list(vals)
            self._means = [0.0] * self._dim
            self._m2 = [0.0] * self._dim
        elif len(vals) != self._dim:
            raise ValueError(f"Expected dim {self._dim}, got {len(vals)}.")

        self._count += 1
        for i, x in enumerate(vals):
            if x < self._mins[i]:
                self._mins[i] = x
            if x > self._maxs[i]:
                self._maxs[i] = x
            delta = x - self._means[i]
            self._means[i] += delta / self._count
            self._m2[i] += delta * (x - self._means[i])

    def summary(self) -> dict[str, Any]:
        """Return count, min, max, mean, and population std vectors."""
        if self._count == 0:
            return {"count": 0, "min": [], "max": [], "mean": [], "std": []}
        assert self._dim is not None
        stds = [math.sqrt(m2 / self._count) for m2 in self._m2]
        return {
            "count": self._count,
            "min": list(self._mins),
            "max": list(self._maxs),
            "mean": list(self._means),
            "std": stds,
        }

