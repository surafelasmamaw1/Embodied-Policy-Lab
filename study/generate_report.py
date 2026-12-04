#!/usr/bin/env python
"""Generate a self-contained HTML report with inline SVG charts from ``summary.json``."""

from __future__ import annotations

import html
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def render_html_report(results: Sequence[dict[str, Any]], title: str = "PushT Imitation-Learning Report") -> str:
    """Render a self-contained HTML summary page with an inline SVG success-rate chart."""
    bars: list[str] = []
    rows_html: list[str] = []
    bar_width = 90
    gap = 30
    chart_height = 160

    for idx, row in enumerate(results):
        name = html.escape(str(row.get("name", f"cond-{idx}")))
        sr_pct = float(row.get("success_rate", 0.0)) * 100.0
        smoothness = float(row.get("mean_smoothness", 0.0))
        chunk = html.escape(str(row.get("chunk_size", "—")))
        seed = html.escape(str(row.get("seed", "—")))

        x = 30 + idx * (bar_width + gap)
        h = max(2.0, (sr_pct / 100.0) * 120.0)
        y = chart_height - 25 - h
        bars.append(
            f'<rect x="{x}" y="{y:.1f}" width="{bar_width}" height="{h:.1f}" rx="4" fill="#2b6cb0" />'
            f'<text x="{x + bar_width / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" font-size="11">{sr_pct:.1f}%</text>'
            f'<text x="{x + bar_width / 2:.1f}" y="{chart_height - 6}" text-anchor="middle" font-size="10">{name}</text>'
        )
        rows_html.append(
            f"<tr><td>{name}</td><td>{chunk}</td><td>{seed}</td>"
            f"<td>{sr_pct:.1f}%</td><td>{smoothness:.4f}</td></tr>"
        )

    svg_width = max(320, 60 + len(results) * (bar_width + gap))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; color: #1a202c; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 1.5rem; }}
    th, td {{ border: 1px solid #cbd5e0; padding: 0.5rem 0.75rem; text-align: left; }}
    th {{ background: #edf2f7; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <svg width="{svg_width}" height="{chart_height}" viewBox="0 0 {svg_width} {chart_height}">
    <line x1="20" y1="{chart_height - 25}" x2="{svg_width - 10}" y2="{chart_height - 25}" stroke="#718096" />
    {''.join(bars)}
  </svg>
  <table>
    <thead><tr><th>Condition</th><th>Chunk Size</th><th>Seed</th><th>Success Rate</th><th>Smoothness</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    summary_path = Path(argv[0]) if argv else Path("study/results/summary.json")
    out_path = summary_path.parent / "report.html"
    results = json.loads(summary_path.read_text(encoding="utf-8"))
    out_path.write_text(render_html_report(results), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
