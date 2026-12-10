#!/usr/bin/env python
"""Lightweight JSON-backed registry for tracking and deduplicating study runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def compute_config_hash(config: dict[str, Any]) -> str:
    """Return a deterministic short SHA-256 fingerprint for a study config dict."""
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


class ExperimentRegistry:
    """Persists completed experiment records keyed by config fingerprint."""

    def __init__(self, registry_path: Path | str) -> None:
        self.path = Path(registry_path)
        self._records: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._records = data

    def has_run(self, config: dict[str, Any]) -> bool:
        """Return True if an identical config has already been registered."""
        return compute_config_hash(config) in self._records

    def register(self, config: dict[str, Any], metrics: dict[str, Any]) -> str:
        """Store ``config`` and ``metrics`` in the registry and save to disk."""
        run_id = compute_config_hash(config)
        self._records[run_id] = {"run_id": run_id, "config": config, "metrics": metrics}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._records, indent=2, ensure_ascii=False), encoding="utf-8")
        return run_id

    def list_runs(self) -> list[dict[str, Any]]:
        """Return all registered experiment records."""
        return list(self._records.values())
