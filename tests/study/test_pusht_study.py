#!/usr/bin/env python

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from study.evaluate_rollouts import evaluate_condition, format_results_markdown  # noqa: E402
from study.run_pusht_study import DEFAULT_CONFIGS, build_eval_command, build_train_command, load_config  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
