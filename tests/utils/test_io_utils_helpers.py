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


if __name__ == "__main__":
    unittest.main()
