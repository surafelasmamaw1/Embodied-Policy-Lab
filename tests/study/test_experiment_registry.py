#!/usr/bin/env python

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from study.experiment_registry import ExperimentRegistry, compute_config_hash  # noqa: E402


class ExperimentRegistryTests(unittest.TestCase):
    def test_register_deduplicate_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reg_path = Path(tmpdir) / "registry.json"
            reg = ExperimentRegistry(reg_path)
            cfg = {"policy_type": "act", "chunk_size": 10, "seed": 42}
            self.assertFalse(reg.has_run(cfg))
            run_id = reg.register(cfg, {"success_rate": 0.75})
            self.assertEqual(run_id, compute_config_hash(cfg))
            self.assertTrue(reg.has_run(cfg))

            reloaded = ExperimentRegistry(reg_path)
            self.assertTrue(reloaded.has_run(cfg))
            self.assertEqual(len(reloaded.list_runs()), 1)


if __name__ == "__main__":
    unittest.main()
