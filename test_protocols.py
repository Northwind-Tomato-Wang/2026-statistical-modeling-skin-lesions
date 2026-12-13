"""检查实验设计中的几个约束，运行时无需下载预训练权重。"""

import unittest

import numpy as np

from lesion_repro.data import Sample, clinical_prompt
from lesion_repro.rich_text_cv import (
    appearance_representation,
    choose_threshold,
    extended_appearance,
)
from lesion_repro.sd_transfer import splits


class ProtocolTests(unittest.TestCase):
    def test_threshold_tie(self):
        scores = np.array([0.9, 0.9] + [0.1] * 18)
        self.assertGreater(choose_threshold(scores), 0.9)
        scores[1] = 0.8
        self.assertEqual(np.sum(scores >= choose_threshold(scores)), 1)

    def test_same_fields(self):
        row = {
            "age_approx": "60",
            "sex": "male",
            "anatom_site_general": "lower extremity",
            "clin_size_long_diam_mm": "3.04",
            "tbp_lv_norm_border": "7.091",
            "tbp_lv_norm_color": "0",
            "tbp_lv_symm_2axis": "0.59",
            "tbp_lv_areaMM2": "3.153",
            "tbp_lv_deltaLBnorm": "5.784",
        }
        prompt = clinical_prompt(row)
        seven, sentence, _ = appearance_representation(row, prompt)
        nine, short, _ = extended_appearance(row, prompt)
        self.assertEqual(seven[:4], [60, 3.0, "male", "lower extremity"])
        self.assertEqual(nine, seven + [3.2, 5.8])
        self.assertIn("3.0 mm", sentence)
        self.assertIn("Area 3.2 mm2. Contrast 5.8.", short)

    def test_nested_budgets(self):
        labels = np.repeat(np.arange(4), [10, 20, 30, 40])
        samples = [Sample(str(i), str(i), int(y)) for i, y in enumerate(labels)]
        for seed, cap, train, test in splits(samples, labels):
            if cap == 5:
                previous = set()
                held_out = test
            self.assertTrue(previous.issubset(train))
            self.assertTrue(set(train).isdisjoint(test))
            np.testing.assert_array_equal(test, held_out)
            if cap == "all":
                self.assertEqual(len(train) + len(test), len(labels))
            else:
                self.assertLessEqual(np.bincount(labels[train]).max(), cap)
            previous = set(train)


if __name__ == "__main__":
    unittest.main()
