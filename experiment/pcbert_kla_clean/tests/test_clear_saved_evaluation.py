from __future__ import annotations

import sys
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_clear_saved import checked_metrics, checked_pcbert_validation  # noqa: E402
from pcbert_kla_clean.stacked_development import run  # noqa: E402


class ClearSavedEvaluationTests(unittest.TestCase):
    def test_pcbert_validation_allows_only_boundary_roundoff(self) -> None:
        records = [SimpleNamespace(name=f"P{i}", position=i + 1, sequence="A" * 25 + "K" + "A" * 25)
                   for i in range(4)]
        labels = np.array([0, 0, 1, 1])
        archived = np.array([0.1, 0.49995, 0.8, 0.9])
        prior = checked_metrics(labels, archived, {"AUPRC": 1.0, "AUC": 1.0,
                                                  "MCC": 1.0}, "test")
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp)
            with (saved / "validation_predictions.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("name", "position", "sequence", "true_label", "score"))
                for record, label, score in zip(records, labels, archived):
                    writer.writerow((record.name, record.position, record.sequence, label, score))
            drifted = archived.copy()
            drifted[1] = 0.50005
            result = checked_pcbert_validation(saved, records, np.arange(4),
                                               labels, drifted, prior, "test")
            self.assertEqual(result["MCC"], prior["MCC"])
            drifted[1] = 0.502
            checked_pcbert_validation(saved, records, np.arange(4),
                                      labels, drifted, prior, "test")
            drifted[1] = 0.51
            with self.assertRaisesRegex(ValueError, "max drift"):
                checked_pcbert_validation(saved, records, np.arange(4),
                                          labels, drifted, prior, "test")
            records[0].name = "wrong"
            with self.assertRaisesRegex(ValueError, "site changed"):
                checked_pcbert_validation(saved, records, np.arange(4),
                                          labels, archived, prior, "test")

    def test_saved_validation_comparison_rejects_mismatch(self) -> None:
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        expected = {"AUPRC": 1.0, "AUC": 1.0, "MCC": 1.0}
        self.assertAlmostEqual(checked_metrics(labels, scores, expected, "test")["AUPRC"], 1.0)
        with self.assertRaisesRegex(ValueError, "did not reproduce"):
            checked_metrics(labels, scores, {**expected, "AUPRC": 0.5}, "test")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            checked_metrics(labels, np.array([0.1, np.nan, 0.8, 0.9]), expected, "test")

    def test_stacked_test_requires_prior_report_before_training(self) -> None:
        with self.assertRaisesRegex(ValueError, "prior validation report"):
            run(Path("missing"), Path("missing"), torch.device("cpu"), seed=42,
                score_internal_test=True)


if __name__ == "__main__":
    unittest.main()
