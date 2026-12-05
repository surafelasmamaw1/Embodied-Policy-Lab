#!/usr/bin/env python

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "signal_filters_standalone", ROOT / "src" / "lerobot" / "utils" / "signal_filters.py"
)
sf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sf)


class SignalFiltersTests(unittest.TestCase):
    def test_ema_smoothing_and_reset(self) -> None:
        ema = sf.ExponentialMovingAverageFilter(alpha=0.5)
        self.assertEqual(ema.update([0.0, 2.0]), [0.0, 2.0])
        self.assertEqual(ema.update([2.0, 4.0]), [1.0, 3.0])
        ema.reset()
        self.assertEqual(ema.update([10.0, 10.0]), [10.0, 10.0])

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            sf.ExponentialMovingAverageFilter(alpha=0.0)
        ema = sf.ExponentialMovingAverageFilter(alpha=0.5)
        with self.assertRaises(ValueError):
            ema.update([])
        ema.update([1.0, 2.0])
        with self.assertRaises(ValueError):
            ema.update([1.0])

    def test_sliding_window_and_median_filters(self) -> None:
        sw = sf.SlidingWindowFilter(window_size=2)
        self.assertEqual(sw.update([1.0, 3.0]), [1.0, 3.0])
        self.assertEqual(sw.update([3.0, 5.0]), [2.0, 4.0])
        self.assertEqual(sw.update([5.0, 7.0]), [4.0, 6.0])

        mf = sf.MedianFilter(window_size=3)
        self.assertEqual(mf.update([1.0]), [1.0])
        self.assertEqual(mf.update([100.0]), [50.5])
        self.assertEqual(mf.update([2.0]), [2.0])


if __name__ == "__main__":
    unittest.main()

