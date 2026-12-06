"""Focused checks for ranking, validation threshold selection, and calibration."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_imbalance_operating_points import (  # noqa: E402
    apply_threshold, calibration, choose_threshold, precision_recall_at_k,
)


class ImbalanceAnalysisTest(unittest.TestCase):
    def test_top_k_ties_resolve_without_labels(self):
        labels = np.array([0, 1, 1, 0])
        scores = np.array([0.9, 0.9, 0.8, 0.1])
        self.assertEqual(precision_recall_at_k(labels, scores, 2)["precision"], 0.5)

    def test_threshold_is_selected_on_validation_only(self):
        labels = np.array([1, 1, 0, 1, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
        selected = choose_threshold(labels, scores, 0.8, min_calls=2)
        self.assertEqual(selected["threshold"], 0.8)
        test = apply_threshold(np.array([0, 1]), np.array([0.85, 0.75]), selected)
        self.assertEqual(test["test_precision"], 0)
        self.assertEqual(test["test_recall"], 0)

    def test_calibration_uses_fixed_bins(self):
        labels = np.array([0, 1])
        scores = np.array([0.0, 1.0])
        result = calibration(labels, scores)
        self.assertEqual(result["brier"], 0)
        self.assertEqual(result["ece_10_equal_width"], 0)
        self.assertEqual(result["bins"][9]["count"], 1)


if __name__ == "__main__":
    unittest.main()
