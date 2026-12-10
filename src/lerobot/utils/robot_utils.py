# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import platform
import time


def precise_sleep(seconds: float, spin_threshold: float = 0.010, sleep_margin: float = 0.005) -> None:
    """
    Wait for `seconds` with better precision than time.sleep alone at the expense of more CPU usage.

    Parameters:
      - seconds: duration to wait
      - spin_threshold: if remaining <= spin_threshold -> spin; otherwise sleep (seconds). Default 10ms
      - sleep_margin: when sleeping leave this much time before deadline to avoid oversleep. Default 5ms

    Note:
        The default parameters are chosen to prioritize timing accuracy over CPU usage for the common 30 FPS use case.
    """
    if seconds <= 0:
        return
    if spin_threshold < 0:
        raise ValueError(f"spin_threshold must be >= 0, got {spin_threshold}")
    if sleep_margin < 0:
        raise ValueError(f"sleep_margin must be >= 0, got {sleep_margin}")

    system = platform.system()
    # On macOS and Windows the scheduler / sleep granularity can make
    # short sleeps inaccurate. Instead of burning CPU for the whole
    # duration, sleep for most of the time and spin for the final few
    # milliseconds to achieve good accuracy with much lower CPU usage.
    if system in ("Darwin", "Windows"):
        end_time = time.perf_counter() + seconds
        while True:
            remaining = end_time - time.perf_counter()
            if remaining <= 0:
                break
            # If there's more than a couple milliseconds left, sleep most
            # of the remaining time and leave a small margin for the final spin.
            if remaining > spin_threshold:
                # Sleep but avoid sleeping past the end by leaving a small margin.
                time.sleep(max(remaining - sleep_margin, 0))
            else:
                # Final short spin to hit precise timing without long sleeps.
                pass
    else:
        # On Linux time.sleep is accurate enough for most uses
        time.sleep(seconds)


def rate_limit_sleep(loop_start: float, target_fps: float) -> float:
    """Sleep for the remaining budget of a control-loop iteration and return elapsed time.

    Args:
        loop_start: Timestamp captured via ``time.perf_counter()`` at the start of the iteration.
        target_fps: Desired control-loop frequency in Hz (must be > 0).

    Returns:
        Total iteration duration in seconds after sleeping.
    """
    if target_fps <= 0:
        raise ValueError(f"target_fps must be > 0, got {target_fps}")
    target_dt = 1.0 / target_fps
    elapsed = time.perf_counter() - loop_start
    remaining = target_dt - elapsed
    if remaining > 0:
        precise_sleep(remaining)
    return time.perf_counter() - loop_start


class ControlLoopProfiler:
    """Tracks control-loop iteration durations to compute achieved FPS and jitter."""

    def __init__(self) -> None:
        self._samples: list[float] = []

    def record(self, duration_seconds: float) -> None:
        """Record a single loop iteration duration in seconds."""
        if duration_seconds < 0:
            raise ValueError(f"duration_seconds must be >= 0, got {duration_seconds}")
        self._samples.append(float(duration_seconds))

    def reset(self) -> None:
        """Clear all recorded timing samples."""
        self._samples.clear()

    def summary(self) -> dict[str, float | int]:
        """Return count, mean/min/max/p95 duration (seconds), and achieved FPS."""
        if not self._samples:
            return {"count": 0, "mean_s": 0.0, "min_s": 0.0, "max_s": 0.0, "p95_s": 0.0, "achieved_fps": 0.0}
        ordered = sorted(self._samples)
        n = len(ordered)
        mean_s = sum(ordered) / n
        p95_idx = min(n - 1, int(0.95 * (n - 1)))
        return {
            "count": n,
            "mean_s": mean_s,
            "min_s": ordered[0],
            "max_s": ordered[-1],
            "p95_s": ordered[p95_idx],
            "achieved_fps": (1.0 / mean_s) if mean_s > 0 else 0.0,
        }


class ControlLoopBudgetMonitor:
    """Tracks deadline misses against a target control-loop frequency."""

    def __init__(self, target_fps: float) -> None:
        if target_fps <= 0:
            raise ValueError(f"target_fps must be > 0, got {target_fps}")
        self.target_fps = float(target_fps)
        self.budget_seconds = 1.0 / self.target_fps
        self.total_ticks = 0
        self.missed_ticks = 0
        self.max_overrun_seconds = 0.0

    def record_tick(self, elapsed_seconds: float) -> bool:
        """Record an iteration duration and return True if within budget."""
        if elapsed_seconds < 0:
            raise ValueError(f"elapsed_seconds must be >= 0, got {elapsed_seconds}")
        self.total_ticks += 1
        overrun = elapsed_seconds - self.budget_seconds
        if overrun > 0:
            self.missed_ticks += 1
            if overrun > self.max_overrun_seconds:
                self.max_overrun_seconds = overrun
            return False
        return True

    def miss_rate(self) -> float:
        """Return fraction of ticks that exceeded the frame budget."""
        return (self.missed_ticks / self.total_ticks) if self.total_ticks else 0.0


class RateLimiter:
    """Deterministic non-blocking rate gate for periodic logging or telemetry."""

    def __init__(self, interval_seconds: float) -> None:
        if interval_seconds <= 0:
            raise ValueError(f"interval_seconds must be > 0, got {interval_seconds}")
        self.interval_seconds = float(interval_seconds)
        self._last_fire: float | None = None

    def reset(self) -> None:
        """Reset the gate so the next ``should_run()`` call returns True."""
        self._last_fire = None

    def should_run(self, now: float | None = None) -> bool:
        """Return True if at least ``interval_seconds`` have elapsed since the last trigger."""
        current = time.perf_counter() if now is None else float(now)
        if self._last_fire is None or (current - self._last_fire) >= self.interval_seconds:
            self._last_fire = current
            return True
        return False
