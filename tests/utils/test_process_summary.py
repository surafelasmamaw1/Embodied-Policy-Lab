#!/usr/bin/env python

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "process_standalone", ROOT / "src" / "lerobot" / "utils" / "process.py"
)
process_mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(process_mod)


class ProcessSummaryTests(unittest.TestCase):
    def test_ensure_multiprocessing_start_method_none_is_noop(self) -> None:
        process_mod.ensure_multiprocessing_start_method(None)

    def test_ensure_multiprocessing_start_method_invalid_raises(self) -> None:
        with self.assertRaises(ValueError):
            process_mod.ensure_multiprocessing_start_method("nonexistent_method")

    def test_get_system_info_summary_keys(self) -> None:
        summary = process_mod.get_system_info_summary()
        self.assertIn("python_version", summary)
        self.assertIn("platform", summary)
        self.assertIn("machine", summary)
        self.assertIn("cpu_count", summary)
        self.assertIn("mp_start_method", summary)
        self.assertTrue(isinstance(summary["python_version"], str) and len(summary["python_version"]) > 0)

    def test_format_system_info_markdown(self) -> None:
        md = process_mod.format_system_info_markdown()
        self.assertIn("**python_version:**", md)
        self.assertIn("**platform:**", md)


if __name__ == "__main__":
    unittest.main()

