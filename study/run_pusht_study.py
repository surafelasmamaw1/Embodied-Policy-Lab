#!/usr/bin/env python
"""Run the PushT ACT chunk-size comparison study (chunk_size=10 vs chunk_size=50).

Designed to run on a free Google Colab T4 GPU or a local machine with ``lerobot[pusht]``
installed. Use ``--dry-run`` to inspect and validate the generated CLI commands without
requiring PyTorch or GPU hardware.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from study.evaluate_rollouts import (  # noqa: E402
    aggregate_seed_results,
    evaluate_condition,
    format_results_csv,
    format_results_markdown,
    load_eval_info,
)
from study.generate_report import render_html_report  # noqa: E402

DEFAULT_CONFIGS = [
    ROOT / "study" / "configs" / "act_pusht_chunk10.json",
    ROOT / "study" / "configs" / "act_pusht_chunk50.json",
]

ALL_CONFIGS = [
    *DEFAULT_CONFIGS,
    ROOT / "study" / "configs" / "act_pusht_temporal_ensemble.json",
    ROOT / "study" / "configs" / "diffusion_pusht.json",
]


def load_config(path: Path) -> dict[str, Any]:
    """Load a study condition JSON config."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_train_command(cfg: dict[str, Any]) -> list[str]:
    """Build the ``lerobot-train`` CLI command for a study condition."""
    cmd = [
        "lerobot-train",
        f"--dataset.repo_id={cfg['dataset_repo_id']}",
        f"--policy.type={cfg['policy_type']}",
    ]
    if "chunk_size" in cfg:
        cmd.append(f"--policy.chunk_size={cfg['chunk_size']}")
    if "n_action_steps" in cfg:
        cmd.append(f"--policy.n_action_steps={cfg['n_action_steps']}")
    if cfg.get("temporal_ensemble_coeff") is not None:
        cmd.append(f"--policy.temporal_ensemble_coeff={cfg['temporal_ensemble_coeff']}")
    cmd.extend(
        [
            "--policy.push_to_hub=false",
            f"--env.type={cfg['env_type']}",
            f"--seed={cfg['seed']}",
            f"--batch_size={cfg['batch_size']}",
            f"--steps={cfg['steps']}",
            f"--eval_freq={cfg['eval_freq']}",
            f"--eval.n_episodes={cfg['eval_n_episodes']}",
            f"--output_dir={cfg['output_dir']}",
        ]
    )
    return cmd


def build_eval_command(cfg: dict[str, Any]) -> list[str]:
    """Build the ``lerobot-eval`` CLI command for the trained checkpoint."""
    pretrained_dir = Path(cfg["output_dir"]) / "checkpoints" / "last" / "pretrained_model"
    eval_output = Path(cfg["output_dir"]) / "eval"
    return [
        "lerobot-eval",
        f"--policy.path={pretrained_dir}",
        f"--env.type={cfg['env_type']}",
        f"--eval.n_episodes={cfg['eval_n_episodes']}",
        f"--seed={cfg['seed']}",
        f"--output_dir={eval_output}",
    ]


def save_comparison_plot(results: list[dict[str, Any]], output_path: Path) -> bool:
    """Generate a side-by-side comparison bar chart if matplotlib is installed."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    names = [r["name"] for r in results]
    success_pcts = [r["success_rate"] * 100.0 for r in results]
    smoothness = [r["mean_smoothness"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(names, success_pcts, color=["#2b6cb0", "#38a169"])
    axes[0].set_title("PushT Success Rate (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Success Rate (%)")

    axes[1].bar(names, smoothness, color=["#d69e2e", "#805ad5"])
    axes[1].set_title("Mean Action Step Smoothness (L2)")
    axes[1].set_ylabel("Step-to-Step L2 Norm (lower = smoother)")

    fig.suptitle("ACT on PushT-v0: Chunk Size 10 vs 50")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=DEFAULT_CONFIGS,
        help="Study JSON config files to run.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "study" / "results",
        help="Directory for summary JSON, Markdown table, and plots.",
    )
    parser.add_argument(
        "--all-configs",
        action="store_true",
        help="Run all study configs including temporal ensembling and Diffusion Policy.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional list of random seeds to sweep across each config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned train/eval commands without executing them.",
    )
    args = parser.parse_args(argv)

    selected = ALL_CONFIGS if args.all_configs else args.configs
    base_configs = [load_config(p) for p in selected]
    configs: list[dict[str, Any]] = []
    for cfg in base_configs:
        seeds = args.seeds if args.seeds is not None else [int(cfg["seed"])]
        for seed in seeds:
            run_cfg = dict(cfg)
            run_cfg["seed"] = seed
            if args.seeds is not None:
                run_cfg["output_dir"] = f"{cfg['output_dir']}_seed{seed}"
            configs.append(run_cfg)
    if args.dry_run:
        for cfg in configs:
            print(f"=== {cfg['name']} ===")
            print("TRAIN:", " ".join(build_train_command(cfg)))
            print("EVAL: ", " ".join(build_eval_command(cfg)))
        return 0

    results: list[dict[str, Any]] = []
    for cfg in configs:
        subprocess.run(build_train_command(cfg), check=True)
        subprocess.run(build_eval_command(cfg), check=True)

        eval_info_path = Path(cfg["output_dir"]) / "eval" / "eval_info.json"
        eval_info = load_eval_info(eval_info_path) if eval_info_path.is_file() else {}
        per_episode = eval_info.get("per_episode", [])
        outcomes = [bool(ep.get("success", False)) for ep in per_episode]
        rewards = [float(ep.get("sum_reward", 0.0)) for ep in per_episode]
        avg_reward = sum(rewards) / len(rewards) if rewards else None

        # Extract per-episode action trajectories if saved by eval_info, otherwise empty.
        trajectories = [ep.get("actions", []) for ep in per_episode if ep.get("actions")]
        results.append(
            evaluate_condition(
                name=cfg["name"],
                chunk_size=cfg["chunk_size"],
                seed=cfg["seed"],
                outcomes=outcomes,
                rollout_trajectories=trajectories,
                avg_max_reward=avg_reward,
            )
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.results_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    table_md = format_results_markdown(results)
    (args.results_dir / "results_table.md").write_text(table_md, encoding="utf-8")
    (args.results_dir / "results.csv").write_text(format_results_csv(results), encoding="utf-8")
    (args.results_dir / "report.html").write_text(render_html_report(results), encoding="utf-8")
    if len(results) > len(base_configs):
        agg = aggregate_seed_results(results)
        (args.results_dir / "aggregated_summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    save_comparison_plot(results, args.results_dir / "pusht_comparison.png")
    print(table_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

