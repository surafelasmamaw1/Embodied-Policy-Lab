#!/usr/bin/env python

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "io_utils_standalone", ROOT / "src" / "lerobot" / "utils" / "io_utils.py"
)
io_utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(io_utils)


class IoUtilsHelpersTests(unittest.TestCase):
    def test_safe_load_json_missing_returns_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "does_not_exist.json"
            self.assertIsNone(io_utils.safe_load_json(missing))
            self.assertEqual(io_utils.safe_load_json(missing, default={"ok": True}), {"ok": True})

    def test_write_and_load_json_creates_parents(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "nested" / "dir" / "data.json"
            payload = {"experiment": "act-v1", "episodes": 10}
            io_utils.write_json(payload, target)
            self.assertTrue(target.is_file())
            self.assertEqual(io_utils.load_json(target), payload)
            self.assertEqual(io_utils.safe_load_json(target), payload)

    def test_atomic_write_json_and_append_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "state" / "checkpoint.json"
            io_utils.atomic_write_json({"step": 100, "loss": 0.02}, json_path)
            self.assertEqual(io_utils.load_json(json_path), {"step": 100, "loss": 0.02})

            log_path = Path(tmpdir) / "logs" / "metrics.jsonl"
            io_utils.append_jsonl({"step": 1, "sr": 0.5}, log_path)
            io_utils.append_jsonl({"step": 2, "sr": 0.8}, log_path)
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()

