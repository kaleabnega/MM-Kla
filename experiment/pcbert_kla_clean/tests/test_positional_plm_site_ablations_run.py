import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pcbert_kla_clean.metrics import compute_binary_metrics
from run_clear_positional_plm_site_ablations import (
    ABLATED, METRICS, SEEDS, summarize, verify_report,
)


class SiteAblationRunTests(unittest.TestCase):
    def test_exactly_24_new_seed_variant_runs(self):
        self.assertEqual(len(ABLATED) * len(SEEDS) - 1, 24)

    def test_summary_uses_sample_standard_deviation(self):
        rows = [{metric: float(i) for metric in METRICS} for i in range(len(SEEDS))]
        summary = summarize(rows)
        self.assertEqual(summary["AUPRC"]["mean"], 2.0)
        self.assertAlmostEqual(summary["AUPRC"]["std"], np.sqrt(2.5))

    def test_saved_site_and_metric_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            records = [SimpleNamespace(name="P1", position=26, label=0),
                       SimpleNamespace(name="P2", position=27, label=1)]
            labels = np.array([0, 1])
            report = {
                "model": "ablation no_esm2_context of single ESM2 site-input model",
                "seed": 123, "lock_sha256": "lock", "proteome_sha256": "proteome",
                "training_rows": 10, "validation_rows": 2,
                "decision_threshold": 0.5, "ensemble_size": 1,
                "heldout_test_scored": False, "selected_epoch": 3,
                "esm2_revision": None,
                "validation_metrics": compute_binary_metrics(labels, [0.1, 0.8], 0.5),
            }
            path = directory / "report.json"
            path.write_text(json.dumps(report))
            with (directory / "validation_predictions.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("accession", "position_1based", "label", "score"))
                writer.writerow(("P1", 26, 0, 0.1))
                writer.writerow(("P2", 27, 1, 0.8))
            self.assertEqual(verify_report(path, 123, "no_esm2_context", "lock",
                                           "proteome", 10, records, labels)["selected_epoch"], 3)
            report["validation_metrics"]["AUPRC"] = 0.5
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                verify_report(path, 123, "no_esm2_context", "lock",
                              "proteome", 10, records, labels)


if __name__ == "__main__":
    unittest.main()
