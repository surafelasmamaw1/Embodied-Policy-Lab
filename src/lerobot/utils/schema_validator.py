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
