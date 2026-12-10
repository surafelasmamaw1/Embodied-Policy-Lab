#!/usr/bin/env python

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "amharic_nlp_standalone", ROOT / "src" / "lerobot" / "utils" / "amharic_nlp.py"
)
am = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(am)


class AmharicNlpTests(unittest.TestCase):
    def test_script_detection_and_normalization(self) -> None:
        self.assertTrue(am.is_ethiopic_char("አ"))
        self.assertFalse(am.is_ethiopic_char("A"))
        self.assertTrue(am.contains_amharic("ቀይ ኩብ አንሳ"))
        self.assertFalse(am.contains_amharic("pick up the red cube"))
        self.assertEqual(am.amharic_char_ratio("   "), 0.0)
        self.assertGreater(am.amharic_char_ratio("ኩብ አንሳ"), 0.9)
        self.assertEqual(am.normalize_amharic_text("ቀይ፡ኩብ፣ አንሳ።"), "ቀይ ኩብ አንሳ")

    def test_ethiopic_to_int(self) -> None:
        self.assertEqual(am.ethiopic_to_int("፩"), 1)
        self.assertEqual(am.ethiopic_to_int("፲፭"), 15)
        self.assertEqual(am.ethiopic_to_int("፪፻፴፬"), 234)
        self.assertEqual(am.ethiopic_to_int("፼"), 10000)
        with self.assertRaises(ValueError):
            am.ethiopic_to_int("")
        with self.assertRaises(ValueError):
            am.ethiopic_to_int("123")

    def test_amharic_robot_command_mapping(self) -> None:
        intents = am.extract_amharic_robot_intents("ቀይ ኩብ አንሳ።")
        self.assertEqual(intents, ["red", "cube", "pick"])
        mixed = am.extract_amharic_robot_intents("T-block ግፋ ወደ ኢላማ")
        self.assertIn("push", mixed)
        self.assertIn("target", mixed)
        translated = am.normalize_amharic_robot_command("ሰማያዊ ብሎክ ወደ ግራ ግፋ")
        self.assertEqual(translated, "blue block ወደ left push")

    def test_compound_splitting_repeat_and_action_plan(self) -> None:
        clauses = am.split_amharic_compound_commands("ቀይ ኩብ አንሳ ከዚያ ጠረጴዛ ላይ አስቀምጥ")
        self.assertEqual(len(clauses), 2)
        self.assertEqual(am.parse_repeat_count("፫ ጊዜ ግፋ"), 3)
        self.assertEqual(am.parse_repeat_count("ኩብ አንሳ"), 1)

        plan = am.parse_amharic_action_plan("ቀይ ኩብ ፪ ጊዜ አንሳ እና ሰማያዊ ብሎክ ግራ ግፋ")
        self.assertEqual(len(plan), 2)
        self.assertEqual(plan[0]["action"], "pick")
        self.assertEqual(plan[0]["color"], "red")
        self.assertEqual(plan[0]["target"], "cube")
        self.assertEqual(plan[0]["repeat"], 2)
        self.assertEqual(plan[1]["action"], "push")
        self.assertEqual(plan[1]["direction"], "left")


if __name__ == "__main__":
    unittest.main()
