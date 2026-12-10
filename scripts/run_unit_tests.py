#!/usr/bin/env python
"""Run all standalone pure-Python unit test suites in ``tests/``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = [
    "tests/utils/test_errors_and_decorators.py",
    "tests/utils/test_robot_utils_timing.py",
    "tests/utils/test_io_utils_helpers.py",
    "tests/utils/test_language_helpers.py",
    "tests/utils/test_process_summary.py",
    "tests/utils/test_safety_limiter.py",
    "tests/utils/test_signal_filters.py",
    "tests/utils/test_episode_buffer.py",
    "tests/utils/test_schema_validator.py",
    "tests/utils/test_amharic_nlp.py",
    "tests/utils/test_pid_controller.py",
    "tests/scholarship/test_kinematics_lab.py",
    "tests/scholarship/test_trajectory_metrics.py",
    "tests/study/test_pusht_study.py",
    "tests/study/test_bilingual_eval.py",
    "tests/study/test_experiment_registry.py",
]


def main() -> int:
    for rel_path in TEST_FILES:
        print(f"Running {rel_path}...")
        proc = subprocess.run([sys.executable, str(ROOT / rel_path)], check=False)
        if proc.returncode != 0:
            return proc.returncode
    print(f"\nAll {len(TEST_FILES)} standalone test suites passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
