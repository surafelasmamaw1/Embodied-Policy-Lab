#!/usr/bin/env python
"""Lightweight in-memory episode recorder with JSONL export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class EpisodeBuffer:
    """Buffers robot rollout steps in memory and exports completed episodes to JSONL."""

    def __init__(self, episode_id: int = 0) -> None:
        self.episode_id = episode_id
        self._steps: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._steps)

    def add_step(
        self,
        *,
        observation: Any,
        action: Any,
        reward: float = 0.0,
        done: bool = False,
        timestamp: float | None = None,
    ) -> None:
        """Append a single transition step to the active episode."""
        self._steps.append(
            {
                "episode_id": self.episode_id,
                "step_index": len(self._steps),
                "observation": observation,
                "action": action,
                "reward": float(reward),
                "done": bool(done),
                "timestamp": timestamp,
            }
        )

    def summary(self) -> dict[str, Any]:
        """Return episode length, cumulative reward, and terminal status."""
        if not self._steps:
            return {"episode_id": self.episode_id, "num_steps": 0, "total_reward": 0.0, "done": False}
        return {
            "episode_id": self.episode_id,
            "num_steps": len(self._steps),
            "total_reward": sum(s["reward"] for s in self._steps),
            "done": self._steps[-1]["done"],
        }

    def flush_jsonl(self, output_path: Path | str) -> Path:
        """Write buffered steps to ``output_path`` in JSONL format and advance episode ID."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as f:
            for step in self._steps:
                f.write(json.dumps(step, ensure_ascii=False) + "\n")
        self._steps.clear()
        self.episode_id += 1
        return target
