#!/usr/bin/env python

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from study.evaluate_rollouts import (  # noqa: E402
    aggregate_seed_results,
    evaluate_condition,
    format_results_csv,
    format_results_markdown,
)
from study.generate_report import render_html_report  # noqa: E402
from study.run_pusht_study import ALL_CONFIGS, DEFAULT_CONFIGS, build_eval_command, build_train_command, load_config, main as study_main  # noqa: E402


class PushTStudyTests(unittest.TestCase):
    def test_configs_and_cli_commands(self) -> None:
        self.assertEqual(len(DEFAULT_CONFIGS), 2)
        cfgs = [load_config(p) for p in DEFAULT_CONFIGS]
        self.assertEqual([c["chunk_size"] for c in cfgs], [10, 50])
        for cfg in cfgs:
            self.assertEqual(cfg["seed"], 42)
            self.assertLessEqual(cfg["n_action_steps"], cfg["chunk_size"])
            train_cmd = build_train_command(cfg)
            eval_cmd = build_eval_command(cfg)
            self.assertIn("--policy.type=act", train_cmd)
            self.assertIn(f"--policy.chunk_size={cfg['chunk_size']}", train_cmd)
            self.assertIn("--env.type=pusht", eval_cmd)

    def test_evaluate_condition_and_markdown_table(self) -> None:
        row = evaluate_condition(
            name="act_pusht_chunk10",
            chunk_size=10,
            seed=42,
            outcomes=[True, False, True, True],
            rollout_trajectories=[
                [[0.0, 0.0], [3.0, 4.0]],
                [[1.0, 1.0], [1.0, 1.0]],
            ],
            predicted_actions=[[1.0, 2.0], [3.0, 4.0]],
            expert_actions=[[1.0, 0.0], [1.0, 4.0]],
            avg_max_reward=0.875,
        )
        self.assertEqual(row["episodes"], 4)
        self.assertEqual(row["successes"], 3)
        self.assertAlmostEqual(row["success_rate"], 0.75)
        self.assertAlmostEqual(row["mean_smoothness"], 2.5)
        self.assertAlmostEqual(row["action_mse"], 2.0)
        self.assertAlmostEqual(row["action_mae"], 1.0)

        md = format_results_markdown([row])
        self.assertIn("| act_pusht_chunk10 | 10 | 42 | 4 | 75.0% | 0.875 | 2.5000 | 2.00000 | 1.00000 |", md)

    def test_all_configs_csv_and_seed_aggregation(self) -> None:
        self.assertEqual(len(ALL_CONFIGS), 4)
        for path in ALL_CONFIGS:
            cfg = load_config(path)
            cmd = build_train_command(cfg)
            self.assertIn(f"--policy.type={cfg['policy_type']}", cmd)

        r1 = evaluate_condition(
            name="act_pusht_chunk10",
            chunk_size=10,
            seed=42,
            outcomes=[True, False],
            rollout_trajectories=[[[0.0, 0.0], [1.0, 0.0]]],
        )
        r2 = evaluate_condition(
            name="act_pusht_chunk10",
            chunk_size=10,
            seed=43,
            outcomes=[True, True],
            rollout_trajectories=[[[0.0, 0.0], [3.0, 0.0]]],
        )
        csv_text = format_results_csv([r1, r2])
        self.assertIn("name,chunk_size,seed,episodes", csv_text)
        agg = aggregate_seed_results([r1, r2])
        self.assertEqual(len(agg), 1)
        self.assertAlmostEqual(agg[0]["success_rate_mean"], 0.75)
        self.assertAlmostEqual(agg[0]["smoothness_mean"], 2.0)

    def test_multi_seed_dry_run(self) -> None:
        exit_code = study_main(["--seeds", "42", "43", "--dry-run"])
        self.assertEqual(exit_code, 0)

    def test_render_html_report(self) -> None:
        html_out = render_html_report(
            [{"name": "act_pusht_chunk10", "chunk_size": 10, "seed": 42, "success_rate": 0.8, "mean_smoothness": 1.25}]
        )
        self.assertIn("<svg", html_out)
        self.assertIn("act_pusht_chunk10", html_out)
        self.assertIn("80.0%", html_out)


if __name__ == "__main__":
    unittest.main()

