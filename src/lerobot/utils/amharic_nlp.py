#!/usr/bin/env python
"""Amharic (Ethiopic script) text utilities for bilingual robotics and VLA pipelines."""

from __future__ import annotations

import re

# Ethiopic Unicode blocks: main (1200-137F), supplement (1380-139F), extended (2D80-2DDF).
_ETHIOPIC_RE = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")
_AMHARIC_PUNCT_RE = re.compile(r"[።፣፤፥፦፧፨፡]+")


def is_ethiopic_char(ch: str) -> bool:
    """Return True if ``ch`` is a character in the Ethiopic Unicode blocks."""
    return len(ch) == 1 and bool(_ETHIOPIC_RE.match(ch))


def contains_amharic(text: str) -> bool:
    """Return True if ``text`` contains at least one Ethiopic character."""
    return bool(_ETHIOPIC_RE.search(text))


def amharic_char_ratio(text: str) -> float:
    """Return the fraction of non-whitespace characters that are Ethiopic."""
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    ethiopic_count = sum(1 for c in non_ws if is_ethiopic_char(c))
    return ethiopic_count / len(non_ws)


def normalize_amharic_text(text: str) -> str:
    """Normalize Amharic punctuation (e.g. ``።``, ``፣``, ``፡``) and collapse whitespace."""
    cleaned = _AMHARIC_PUNCT_RE.sub(" ", text)
    return " ".join(cleaned.split())
