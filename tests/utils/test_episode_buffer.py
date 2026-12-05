#!/usr/bin/env python

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "episode_buffer_standalone", ROOT / "src" / "lerobot" / "utils" / "episode_buffer.py"
)
eb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eb)


class EpisodeBufferTests(unittest.TestCase):
    def test_add_step_summary_and_flush_jsonl(self) -> None:
        buf = eb.EpisodeBuffer(episode_id=7)
        self.assertEqual(len(buf), 0)
        buf.add_step(observation=[0.1, 0.2], action=[0.5, -0.5], reward=0.25, done=False, timestamp=0.0)
        buf.add_step(observation=[0.3, 0.4], action=[0.1, 0.1], reward=0.75, done=True, timestamp=0.033)
        self.assertEqual(len(buf), 2)
        summary = buf.summary()
        self.assertEqual(summary["episode_id"], 7)
        self.assertEqual(summary["num_steps"], 2)
        self.assertAlmostEqual(summary["total_reward"], 1.0)
        self.assertTrue(summary["done"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "episodes.jsonl"
            buf.flush_jsonl(out)
            self.assertEqual(len(buf), 0)
            self.assertEqual(buf.episode_id, 8)
            records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[1]["step_index"], 1)


if __name__ == "__main__":
    unittest.main()
