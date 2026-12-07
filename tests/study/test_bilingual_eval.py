#!/usr/bin/env python

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from study.bilingual_eval import evaluate_bilingual_prompts  # noqa: E402


class BilingualEvalTests(unittest.TestCase):
    def test_bilingual_prompts_accuracy(self) -> None:
        report = evaluate_bilingual_prompts()
        self.assertEqual(report["total"], 6)
        self.assertEqual(report["matched"], 6)
        self.assertAlmostEqual(report["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
