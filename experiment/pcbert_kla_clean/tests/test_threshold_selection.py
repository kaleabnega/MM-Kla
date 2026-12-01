import unittest

import numpy as np

from pcbert_kla_clean.threshold_selection import mcc_threshold


class ThresholdSelectionTests(unittest.TestCase):
    def test_perfect_separation(self):
        threshold, score = mcc_threshold([1, 1, 0, 0], [0.9, 0.6, 0.4, 0.1])
        self.assertEqual(threshold, 0.6)
        self.assertEqual(score, 1.0)

    def test_tied_scores_are_grouped(self):
        threshold, score = mcc_threshold([1, 0, 1, 0], [0.9, 0.9, 0.6, 0.1])
        self.assertEqual(threshold, 0.6)
        self.assertGreater(score, 0)

    def test_constant_scores_have_zero_mcc(self):
        threshold, score = mcc_threshold([1, 0, 1, 0], [0.2] * 4)
        self.assertEqual(threshold, 0.2)
        self.assertEqual(score, 0.0)

    def test_invalid_inputs(self):
        for labels, scores in (
            ([1, 1], [0.8, 0.2]),
            ([0, 1], [0.8, np.nan]),
            ([0, 1], [0.8, 1.1]),
            ([0, 1], [0.8]),
        ):
            with self.subTest(labels=labels, scores=scores):
                with self.assertRaises(ValueError):
                    mcc_threshold(labels, scores)


if __name__ == "__main__":
    unittest.main()
