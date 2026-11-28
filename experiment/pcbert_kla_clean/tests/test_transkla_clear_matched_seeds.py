import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_transkla_clear_matched_seeds import METRICS, SEEDS, read_controls, summarize


class MatchedSeedSummaryTests(unittest.TestCase):
    def test_summary_requires_five_rows(self):
        with self.assertRaises(ValueError):
            summarize([{metric: 0.5 for metric in METRICS}])
        rows = [{metric: 0.1 * index for metric in METRICS}
                for index in range(len(SEEDS))]
        self.assertAlmostEqual(summarize(rows)["AUPRC"]["mean"], 0.2)

    def test_controls_must_match_locked_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for seed in SEEDS:
                path = root / f"seed_{seed}" / "multiscale_local" / "report.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({
                    "seed": seed, "ensemble_size": 1, "heldout_test_scored": False,
                    "lock_sha256": "lock", "proteome_sha256": "proteome",
                    "training_rows": 20, "validation_rows": 5,
                    "decision_threshold": 0.5,
                    "validation_metrics": {metric: 0.5 for metric in METRICS},
                }))
            self.assertEqual(len(read_controls(root, "lock", "proteome", 20, 5)), 5)
            with self.assertRaises(ValueError):
                read_controls(root, "wrong-lock", "proteome", 20, 5)


if __name__ == "__main__":
    unittest.main()
