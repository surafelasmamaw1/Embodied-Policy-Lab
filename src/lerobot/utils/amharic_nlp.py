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


_ETHIOPIC_NUMERALS: dict[str, int] = {
    "፩": 1,
    "፪": 2,
    "፫": 3,
    "፬": 4,
    "፭": 5,
    "፮": 6,
    "፯": 7,
    "፰": 8,
    "፱": 9,
    "፲": 10,
    "፳": 20,
    "፴": 30,
    "፵": 40,
    "፶": 50,
    "፷": 60,
    "፸": 70,
    "፹": 80,
    "፺": 90,
    "፻": 100,
    "፼": 10000,
}


def ethiopic_to_int(numeral: str) -> int:
    """Convert an Ethiopic (Ge'ez) numeral string (1..999999) into an integer."""
    cleaned = numeral.strip()
    if not cleaned:
        raise ValueError("numeral must be a non-empty string.")
    total = 0
    current = 0
    for ch in cleaned:
        if ch not in _ETHIOPIC_NUMERALS:
            raise ValueError(f"Unsupported Ethiopic numeral character: {ch!r}")
        val = _ETHIOPIC_NUMERALS[ch]
        if val == 100:
            current = (current or 1) * 100
            total += current
            current = 0
        elif val == 10000:
            total = (total + (current or 1)) * 10000
            current = 0
        else:
            current += val
    return total + current


AMHARIC_ROBOT_LEXICON: dict[str, str] = {
    "አንሳ": "pick",
    "ያዝ": "grasp",
    "አስቀምጥ": "place",
    "ግፋ": "push",
    "ጎትት": "pull",
    "ክፈት": "open",
    "ዝጋ": "close",
    "አቁም": "stop",
    "ግራ": "left",
    "ቀኝ": "right",
    "ፊት": "forward",
    "ኋላ": "backward",
    "ላይ": "up",
    "ታች": "down",
    "ቀይ": "red",
    "ሰማያዊ": "blue",
    "አረንጓዴ": "green",
    "ቢጫ": "yellow",
    "ኩብ": "cube",
    "ብሎክ": "block",
    "ጠረጴዛ": "table",
    "ኢላማ": "target",
}


def extract_amharic_robot_intents(command: str) -> list[str]:
    """Extract canonical English robotics intent tokens from an Amharic or mixed command."""
    normalized = normalize_amharic_text(command)
    tokens = normalized.split()
    intents: list[str] = []
    for tok in tokens:
        if tok in AMHARIC_ROBOT_LEXICON:
            mapped = AMHARIC_ROBOT_LEXICON[tok]
            if mapped not in intents:
                intents.append(mapped)
        elif tok.isascii() and tok.isalpha():
            lowered = tok.lower()
            if lowered not in intents:
                intents.append(lowered)
    return intents


def normalize_amharic_robot_command(command: str) -> str:
    """Translate known Amharic robotics terms into a canonical English prompt string."""
    normalized = normalize_amharic_text(command)
    mapped_tokens = [AMHARIC_ROBOT_LEXICON.get(tok, tok) for tok in normalized.split()]
    return " ".join(mapped_tokens)


_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:እና|ከዚያ|፣)\s*")
_ACTIONS = {"pick", "grasp", "place", "push", "pull", "open", "close", "stop"}
_COLORS = {"red", "blue", "green", "yellow"}
_DIRECTIONS = {"left", "right", "forward", "backward", "up", "down"}
_OBJECTS = {"cube", "block", "table", "target"}


def split_amharic_compound_commands(command: str) -> list[str]:
    """Split a compound Amharic instruction on ``እና``, ``ከዚያ``, or ``፣``."""
    parts = [normalize_amharic_text(p) for p in _CLAUSE_SPLIT_RE.split(command)]
    return [p for p in parts if p]


def parse_repeat_count(clause: str) -> int:
    """Extract an Ethiopic or ASCII repetition count from a clause (defaults to 1)."""
    for tok in normalize_amharic_text(clause).split():
        if all(ch in _ETHIOPIC_NUMERALS for ch in tok):
            return max(1, ethiopic_to_int(tok))
        if tok.isascii() and tok.isdigit():
            return max(1, int(tok))
    return 1


def parse_amharic_action_plan(command: str) -> list[dict[str, object]]:
    """Parse a compound Amharic/mixed command into structured robot action steps."""
    plan: list[dict[str, object]] = []
    for clause in split_amharic_compound_commands(command):
        intents = extract_amharic_robot_intents(clause)
        step = {
            "raw_clause": clause,
            "action": next((t for t in intents if t in _ACTIONS), None),
            "color": next((t for t in intents if t in _COLORS), None),
            "target": next((t for t in intents if t in _OBJECTS), None),
            "direction": next((t for t in intents if t in _DIRECTIONS), None),
            "repeat": parse_repeat_count(clause),
        }
        plan.append(step)
    return plan
