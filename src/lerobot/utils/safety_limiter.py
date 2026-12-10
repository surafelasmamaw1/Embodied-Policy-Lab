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


class VelocityAccelerationLimiter:
    """Clamps per-step velocity (delta) and acceleration (second difference) on joint vectors."""

    def __init__(self, max_velocity: float, max_acceleration: float) -> None:
        if max_velocity <= 0 or max_acceleration <= 0:
            raise ValueError("max_velocity and max_acceleration must both be > 0.")
        self.max_velocity = float(max_velocity)
        self.max_acceleration = float(max_acceleration)
        self._prev_pos: list[float] | None = None
        self._prev_vel: list[float] | None = None

    def reset(self) -> None:
        """Clear previous position and velocity history."""
        self._prev_pos = None
        self._prev_vel = None

    def step(self, target_pos: list[float] | tuple[float, ...], dt: float) -> list[float]:
        """Return a rate- and acceleration-limited position for step size ``dt``."""
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        pos = [float(x) for x in target_pos]
        if self._prev_pos is None:
            self._prev_pos = list(pos)
            self._prev_vel = [0.0] * len(pos)
            return list(pos)
        if len(pos) != len(self._prev_pos):
            raise ValueError(f"Expected dim {len(self._prev_pos)}, got {len(pos)}.")
        assert self._prev_vel is not None
        new_pos: list[float] = []
        new_vel: list[float] = []
        for p, prev_p, prev_v in zip(pos, self._prev_pos, self._prev_vel, strict=True):
            desired_v = (p - prev_p) / dt
            dv = max(-self.max_acceleration * dt, min(self.max_acceleration * dt, desired_v - prev_v))
            clamped_v = max(-self.max_velocity, min(self.max_velocity, prev_v + dv))
            new_vel.append(clamped_v)
            new_pos.append(prev_p + clamped_v * dt)
        self._prev_pos = new_pos
        self._prev_vel = new_vel
        return list(new_pos)

