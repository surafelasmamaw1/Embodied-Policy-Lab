#!/usr/bin/env python
"""Evaluate Amharic and mixed Amharic-English robotics instruction normalization."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_AM_SPEC = importlib.util.spec_from_file_location(
    "amharic_nlp_eval", ROOT / "src" / "lerobot" / "utils" / "amharic_nlp.py"
)
_am = importlib.util.module_from_spec(_AM_SPEC)
_AM_SPEC.loader.exec_module(_am)

DEFAULT_BENCHMARK_PATH = ROOT / "study" / "configs" / "bilingual_prompts_am_en.json"


def evaluate_bilingual_prompts(benchmark_path: Path = DEFAULT_BENCHMARK_PATH) -> dict[str, Any]:
    """Score intent extraction recall across Amharic, mixed, and English robotics prompts."""
    cases = json.loads(benchmark_path.read_text(encoding="utf-8"))
    total = len(cases)
    exact_matches = 0
    per_case: list[dict[str, Any]] = []

    for case in cases:
        extracted = _am.extract_amharic_robot_intents(case["prompt"])
        expected = list(case["expected_intents"])
        matched = all(intent in extracted for intent in expected)
        if matched:
            exact_matches += 1
        per_case.append(
            {
                "id": case["id"],
                "language": case["language"],
                "matched": matched,
                "extracted": extracted,
                "expected": expected,
                "normalized": _am.normalize_amharic_robot_command(case["prompt"]),
            }
        )

    return {
        "total": total,
        "matched": exact_matches,
        "accuracy": (exact_matches / total) if total else 0.0,
        "cases": per_case,
    }


if __name__ == "__main__":
    report = evaluate_bilingual_prompts()
    print(f"Bilingual Intent Accuracy: {report['matched']}/{report['total']} ({report['accuracy']*100:.1f}%)")
    sys.exit(0 if report["matched"] == report["total"] else 1)
