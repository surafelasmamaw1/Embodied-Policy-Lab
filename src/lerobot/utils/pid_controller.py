#!/usr/bin/env python
"""Discrete PID controller with integral anti-windup and output clamping."""

from __future__ import annotations


class PIDController:
    """Discrete-time PID controller for joint-position or velocity tracking."""

    def __init__(
        self,
        kp: float,
        ki: float = 0.0,
        kd: float = 0.0,
        *,
        output_limits: tuple[float, float] | None = None,
        integral_limits: tuple[float, float] | None = None,
    ) -> None:
        if output_limits is not None and output_limits[0] > output_limits[1]:
            raise ValueError(f"Invalid output_limits: {output_limits}")
        if integral_limits is not None and integral_limits[0] > integral_limits[1]:
            raise ValueError(f"Invalid integral_limits: {integral_limits}")
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.output_limits = output_limits
        self.integral_limits = integral_limits
        self._integral = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        """Reset accumulated integral and previous error state."""
        self._integral = 0.0
        self._prev_error = None

    def step(self, setpoint: float, measurement: float, dt: float) -> float:
        """Compute one PID control output for ``dt`` seconds."""
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        error = float(setpoint) - float(measurement)
        self._integral += error * dt
        if self.integral_limits is not None:
            low, high = self.integral_limits
            self._integral = max(low, min(high, self._integral))
        derivative = 0.0 if self._prev_error is None else (error - self._prev_error) / dt
        self._prev_error = error
        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        if self.output_limits is not None:
            low, high = self.output_limits
            output = max(low, min(high, output))
        return output
