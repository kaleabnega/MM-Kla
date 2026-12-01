import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pcbert_kla_clean.metrics import compute_binary_metrics
from run_clear_positional_plm_site_skip_five_seeds import (
    SEEDS, summarize, verify_saved_run,
)


class FiveSeedSummaryTests(unittest.TestCase):
    def test_mean_and_sample_standard_deviation(self):
        rows = [{"AUPRC": float(i), "AUC": float(i), "MCC": float(i),
                 "F1": float(i), "Pre": float(i), "Rec": float(i),
                 "SP": float(i), "ACC": float(i)} for i in range(len(SEEDS))]
        result = summarize(rows)
        self.assertEqual(result["AUPRC"]["mean"], 2.0)
        self.assertAlmostEqual(result["AUPRC"]["std"], np.sqrt(2.5))

    def test_saved_run_identity_and_metrics_are_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            records = [SimpleNamespace(name="P1", position=26, label=0),
                       SimpleNamespace(name="P2", position=27, label=1)]
            labels = np.array([0, 1])
            scores = np.array([0.1, 0.8])
            metrics = compute_binary_metrics(labels, scores, 0.5)
            report = {
                "seed": 42, "lock_sha256": "lock", "proteome_sha256": "proteome",
                "training_rows": 10, "validation_rows": 2, "ensemble_size": 1,
                "decision_threshold": 0.5, "heldout_test_scored": False,
                "selected_epoch": 3, "model": "full-protein ESM2 and site skip",
                "esm2_revision": "a695f6045e2e32885fa60af20c13cb35398ce30c",
                "validation_metrics": metrics,
            }
            path = directory / "report.json"
            path.write_text(json.dumps(report))
            predictions = directory / "validation_predictions.csv"
            with predictions.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("accession", "position_1based", "label", "score"))
                writer.writerow(("P1", 26, 0, 0.1))
                writer.writerow(("P2", 27, 1, 0.8))
            verified = verify_saved_run(
                path, 42, "site_skip", "lock", "proteome", 10, records, labels,
            )
            self.assertEqual(verified["selected_epoch"], 3)
            with predictions.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("accession", "position_1based", "label", "score"))
                writer.writerow(("P1", 26, 0, 0.1))
                writer.writerow(("P3", 27, 1, 0.8))
            with self.assertRaises(ValueError):
                verify_saved_run(path, 42, "site_skip", "lock", "proteome", 10,
                                 records, labels)


if __name__ == "__main__":
    unittest.main()
