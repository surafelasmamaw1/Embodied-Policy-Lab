#!/usr/bin/env python
"""Safety clamping utilities for robot joint-space and Cartesian action dictionaries."""

from __future__ import annotations

import time
from collections.abc import Mapping

from .errors import DeviceTimeoutError


class ActionSafetyLimiter:
    """Clamp robot action dictionaries to safe joint bounds and per-step delta limits."""

    def __init__(
        self,
        bounds: Mapping[str, tuple[float, float]] | None = None,
        max_delta: float | None = None,
    ) -> None:
        if max_delta is not None and max_delta <= 0:
            raise ValueError(f"max_delta must be > 0, got {max_delta}")
        self.bounds: dict[str, tuple[float, float]] = {}
        if bounds:
            for key, (low, high) in bounds.items():
                if low > high:
                    raise ValueError(f"Invalid bounds for {key!r}: ({low}, {high})")
                self.bounds[key] = (float(low), float(high))
        self.max_delta = max_delta
        self._last_action: dict[str, float] | None = None

    def reset(self) -> None:
        """Clear the previous action state used for delta rate-limiting."""
        self._last_action = None

    def clamp(self, action: Mapping[str, float]) -> dict[str, float]:
        """Return a safely clamped copy of ``action`` and update internal state."""
        safe: dict[str, float] = {}
        for key, raw_val in action.items():
            val = float(raw_val)
            if self.max_delta is not None and self._last_action is not None and key in self._last_action:
                prev = self._last_action[key]
                delta = val - prev
                if delta > self.max_delta:
                    val = prev + self.max_delta
                elif delta < -self.max_delta:
                    val = prev - self.max_delta
            if key in self.bounds:
                low, high = self.bounds[key]
                val = max(low, min(high, val))
            safe[key] = val
        self._last_action = dict(safe)
        return safe


class ActionWatchdog:
    """Detects stale control-loop commands when updates exceed ``timeout_seconds``."""

    def __init__(self, timeout_seconds: float = 0.5) -> None:
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds}")
        self.timeout_seconds = float(timeout_seconds)
        self._last_update: float | None = None

    def mark_updated(self, now: float | None = None) -> None:
        """Record the timestamp of a fresh action/heartbeat."""
        self._last_update = time.perf_counter() if now is None else float(now)

    def reset(self) -> None:
        """Clear the watchdog timestamp."""
        self._last_update = None

    def is_expired(self, now: float | None = None) -> bool:
        """Return True if the watchdog has been armed and exceeded ``timeout_seconds``."""
        if self._last_update is None:
            return False
        current = time.perf_counter() if now is None else float(now)
        return (current - self._last_update) > self.timeout_seconds

    def require_fresh(self, now: float | None = None) -> None:
        """Raise ``DeviceTimeoutError`` if the watchdog has expired."""
        if self.is_expired(now=now):
            raise DeviceTimeoutError(
                "Control command watchdog expired.",
                timeout_seconds=self.timeout_seconds,
            )

