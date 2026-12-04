#!/usr/bin/env python
"""Lightweight signal smoothing filters for robot action streams."""

from __future__ import annotations

from collections.abc import Sequence


class ExponentialMovingAverageFilter:
    """Smooths sequential action vectors with an exponential moving average (EMA).

    ``y_t = alpha * x_t + (1 - alpha) * y_{t-1}``
    """

    def __init__(self, alpha: float = 0.3) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0.0, 1.0], got {alpha}")
        self.alpha = alpha
        self._state: list[float] | None = None

    def reset(self) -> None:
        """Reset filter state before starting a new episode."""
        self._state = None

    def update(self, sample: Sequence[float]) -> list[float]:
        """Filter a new action vector and return the smoothed output."""
        if not sample:
            raise ValueError("sample must be a non-empty sequence.")
        values = [float(v) for v in sample]
        if self._state is None:
            self._state = values
            return list(self._state)
        if len(values) != len(self._state):
            raise ValueError(f"Expected sample of length {len(self._state)}, got {len(values)}.")
        one_minus = 1.0 - self.alpha
        self._state = [self.alpha * x + one_minus * y for x, y in zip(values, self._state, strict=True)]
        return list(self._state)
