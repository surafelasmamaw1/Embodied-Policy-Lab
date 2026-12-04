#!/usr/bin/env python

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "language_standalone", ROOT / "src" / "lerobot" / "utils" / "language.py"
)
lang = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lang)


class LanguageHelpersTests(unittest.TestCase):
    def test_semantic_message_content_text_and_normalize(self) -> None:
        convo = [
            {"role": "system", "content": "You control a robot arm."},
            {"role": "user", "content": [{"type": "text", "text": "Pick up the red cube"}]},
        ]
        normalized = lang.normalize_semantic_messages(convo, policy_name="test_policy", batch_size=1)
        self.assertEqual(len(normalized), 1)
        self.assertEqual(
            lang.last_semantic_message_text(normalized[0], role="user"),
            "Pick up the red cube",
        )

    def test_has_semantic_role_and_count_words(self) -> None:
        convo = [
            {"role": "system", "content": "Be safe."},
            {"role": "user", "content": "Grasp the mug handle carefully"},
        ]
        self.assertTrue(lang.has_semantic_role(convo, "system"))
        self.assertFalse(lang.has_semantic_role(convo, "assistant"))
        self.assertEqual(lang.count_semantic_words(convo), 7)
        self.assertEqual(lang.count_semantic_words(convo, role="user"), 5)
        self.assertEqual(lang.count_semantic_words(convo, role="assistant"), 0)

    def test_truncate_and_extract_keywords(self) -> None:
        convo = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "turn1"},
            {"role": "assistant", "content": "turn2"},
            {"role": "user", "content": "Pick and place the cube"},
        ]
        trimmed = lang.truncate_semantic_messages(convo, max_non_system=2)
        self.assertEqual([m["content"] for m in trimmed], ["sys", "turn2", "Pick and place the cube"])
        with self.assertRaises(ValueError):
            lang.truncate_semantic_messages(convo, max_non_system=-1)
        kws = lang.extract_action_keywords("Pick up and push the T-block", ["push", "grasp", "pick"])
        self.assertEqual(kws, ["pick", "push"])


if __name__ == "__main__":
    unittest.main()

