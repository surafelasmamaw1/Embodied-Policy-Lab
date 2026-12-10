#!/usr/bin/env python
"""Lightweight signal smoothing filters for robot action streams."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from statistics import median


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


class SlidingWindowFilter:
    """Computes a moving-average over the most recent ``window_size`` action vectors."""

    def __init__(self, window_size: int = 5) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = window_size
        self._window: deque[list[float]] = deque(maxlen=window_size)
        self._dim: int | None = None

    def reset(self) -> None:
        """Clear buffered samples."""
        self._window.clear()
        self._dim = None

    def update(self, sample: Sequence[float]) -> list[float]:
        """Append ``sample`` and return the element-wise window mean."""
        if not sample:
            raise ValueError("sample must be a non-empty sequence.")
        values = [float(v) for v in sample]
        if self._dim is None:
            self._dim = len(values)
        elif len(values) != self._dim:
            raise ValueError(f"Expected sample of length {self._dim}, got {len(values)}.")
        self._window.append(values)
        n = len(self._window)
        return [sum(row[i] for row in self._window) / n for i in range(self._dim)]


class MedianFilter:
    """Computes an element-wise running median to reject outlier sensor/action spikes."""

    def __init__(self, window_size: int = 5) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = window_size
        self._window: deque[list[float]] = deque(maxlen=window_size)
        self._dim: int | None = None

    def reset(self) -> None:
        """Clear buffered samples."""
        self._window.clear()
        self._dim = None

    def update(self, sample: Sequence[float]) -> list[float]:
        """Append ``sample`` and return the element-wise median."""
        if not sample:
            raise ValueError("sample must be a non-empty sequence.")
        values = [float(v) for v in sample]
        if self._dim is None:
            self._dim = len(values)
        elif len(values) != self._dim:
            raise ValueError(f"Expected sample of length {self._dim}, got {len(values)}.")
        self._window.append(values)
        return [float(median(row[i] for row in self._window)) for i in range(self._dim)]


class KalmanFilter1D:
    """Scalar 1D Kalman filter for noisy joint-angle or distance sensor readings."""

    def __init__(
        self,
        process_variance: float = 1e-3,
        measurement_variance: float = 1e-2,
        initial_estimate: float = 0.0,
        initial_covariance: float = 1.0,
    ) -> None:
        if process_variance <= 0 or measurement_variance <= 0 or initial_covariance <= 0:
            raise ValueError("Variances and initial_covariance must be > 0.")
        self.q = float(process_variance)
        self.r = float(measurement_variance)
        self._initial_estimate = float(initial_estimate)
        self._initial_covariance = float(initial_covariance)
        self.estimate = self._initial_estimate
        self.covariance = self._initial_covariance

    def reset(self, estimate: float | None = None) -> None:
        """Reset state estimate and error covariance."""
        self.estimate = self._initial_estimate if estimate is None else float(estimate)
        self.covariance = self._initial_covariance

    def update(self, measurement: float) -> float:
        """Perform predict + measurement update and return the filtered estimate."""
        # Predict
        pred_cov = self.covariance + self.q
        # Update
        gain = pred_cov / (pred_cov + self.r)
        self.estimate = self.estimate + gain * (float(measurement) - self.estimate)
        self.covariance = (1.0 - gain) * pred_cov
        return self.estimate

