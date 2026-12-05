#!/usr/bin/env python

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "schema_validator_standalone", ROOT / "src" / "lerobot" / "utils" / "schema_validator.py"
)
sv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sv)


class SchemaValidatorTests(unittest.TestCase):
    def test_valid_episode_passes(self) -> None:
        validator = sv.TrajectorySchemaValidator(expected_action_dim=2, expected_state_dim=3)
        validator.validate_episode(
            [
                {"action": [0.1, 0.2], "state": [1.0, 2.0, 3.0], "timestamp": 0.0},
                {"action": [0.3, 0.4], "state": [1.1, 2.1, 3.1], "timestamp": 0.033},
            ]
        )

    def test_rejects_nan_wrong_dim_and_non_monotonic_timestamps(self) -> None:
        validator = sv.TrajectorySchemaValidator(expected_action_dim=2)
        with self.assertRaises(ValueError):
            validator.validate_episode([])
        with self.assertRaises(ValueError):
            validator.validate_episode([{"action": [float("nan"), 0.0]}])
        with self.assertRaises(ValueError):
            validator.validate_episode([{"action": [0.1]}])
        with self.assertRaises(ValueError):
            validator.validate_episode(
                [
                    {"action": [0.1, 0.2], "timestamp": 1.0},
                    {"action": [0.1, 0.2], "timestamp": 0.5},
                ]
            )


if __name__ == "__main__":
    unittest.main()
