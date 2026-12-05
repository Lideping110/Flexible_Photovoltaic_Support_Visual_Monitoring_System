# -*- coding: utf-8 -*-
"""G3 必须真正执行 f1_max_hz，防止上限配置变成死参数。"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frequency_gate as fg


def analyze_sine(freq_hz, f1_max_hz):
    fs = 10.0
    t = np.arange(300) / fs
    y = 20.0 * np.sin(2 * np.pi * freq_hz * t)
    params = fg.merge_params({"f1_max_hz": f1_max_hz,
                              "noise_floor_mg": 1.0})
    return fg.analyze_window(0, t, y, fs, params, 1.0)


class FrequencyGateUpperLimit(unittest.TestCase):
    def test_high_frequency_rejected_by_g3(self):
        result = analyze_sine(4.0, 3.0)
        self.assertGreater(result["f1_hz"], 3.0)
        self.assertFalse(result["g3"])
        self.assertFalse(result["valid"])
        self.assertEqual(result["g3_max_hz"], 3.0)

    def test_zero_disables_upper_limit(self):
        result = analyze_sine(4.0, 0.0)
        self.assertTrue(result["g3"])
        self.assertTrue(result["valid"])
        self.assertIsNone(result["g3_max_hz"])

    def test_normal_frequency_still_valid(self):
        result = analyze_sine(2.0, 3.0)
        self.assertTrue(result["g3"])
        self.assertTrue(result["valid"])
        self.assertLessEqual(result["f1_hz"], 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
