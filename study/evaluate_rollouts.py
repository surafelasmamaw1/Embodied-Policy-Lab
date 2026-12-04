#!/usr/bin/env python
"""Evaluate PushT rollouts using trajectory_metrics alongside environment success rate."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scholarship.labs.trajectory_metrics import (  # noqa: E402
    action_mae,
    action_mse,
    summarize_rollouts,
    trajectory_smoothness,
)


def evaluate_condition(
    *,
    name: str,
    chunk_size: int,
    seed: int,
    outcomes: Sequence[bool],
    rollout_trajectories: Sequence[Sequence[Sequence[float]]],
    predicted_actions: Sequence[Sequence[float]] | None = None,
    expert_actions: Sequence[Sequence[float]] | None = None,
    avg_max_reward: float | None = None,
) -> dict[str, Any]:
    """Compute rollout success rate, trajectory smoothness, and optional offline action error."""
    rollout_summary = summarize_rollouts(outcomes)
    smoothness_values = [trajectory_smoothness(traj) for traj in rollout_trajectories]
    mean_smoothness = (
        sum(smoothness_values) / len(smoothness_values) if smoothness_values else 0.0
    )

    mse = None
    mae = None
    if predicted_actions is not None and expert_actions is not None:
        mse = action_mse(predicted_actions, expert_actions)
        mae = action_mae(predicted_actions, expert_actions)

    return {
        "name": name,
        "chunk_size": chunk_size,
        "seed": seed,
        "episodes": rollout_summary["episodes"],
        "successes": rollout_summary["successes"],
        "success_rate": rollout_summary["success_rate"],
        "avg_max_reward": avg_max_reward,
        "mean_smoothness": mean_smoothness,
        "action_mse": mse,
        "action_mae": mae,
    }


def format_results_markdown(results: Sequence[dict[str, Any]]) -> str:
    """Format evaluated study conditions into a Markdown comparison table."""
    lines = [
        "| Condition | Chunk Size | Seed | Episodes | Success Rate | Avg Max Reward | Smoothness (L2 step) | Offline Action MSE | Offline Action MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        reward_str = f"{row['avg_max_reward']:.3f}" if row.get("avg_max_reward") is not None else "—"
        mse_str = f"{row['action_mse']:.5f}" if row.get("action_mse") is not None else "—"
        mae_str = f"{row['action_mae']:.5f}" if row.get("action_mae") is not None else "—"
        lines.append(
            f"| {row['name']} | {row['chunk_size']} | {row['seed']} | {row['episodes']} | "
            f"{row['success_rate'] * 100:.1f}% | {reward_str} | {row['mean_smoothness']:.4f} | "
            f"{mse_str} | {mae_str} |"
        )
    return "\n".join(lines) + "\n"


def load_eval_info(eval_info_path: Path) -> dict[str, Any]:
    """Load a ``lerobot-eval`` ``eval_info.json`` file if present."""
    with open(eval_info_path, encoding="utf-8") as f:
        return json.load(f)
