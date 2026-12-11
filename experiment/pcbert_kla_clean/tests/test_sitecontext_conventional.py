import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_clear_sitecontext_conventional import (  # noqa: E402
    ESM2_DEFINITION, ESM2_REVISION, assemble_features, encode_local_windows,
    load_esm2_cache, select_and_fit,
)


class SiteContextConventionalTests(unittest.TestCase):
    def test_local_encoding_preserves_order_and_center(self):
        first = SimpleNamespace(sequence="A" * 24 + "C" + "K" + "C" * 25)
        second = SimpleNamespace(sequence="C" + "A" * 24 + "K" + "C" * 25)
        encoded = encode_local_windows([first, second])
        self.assertEqual(encoded.shape, (2, 1020))
        np.testing.assert_array_equal(encoded.sum(axis=1), [51, 51])
        self.assertFalse(np.array_equal(encoded[0], encoded[1]))
        self.assertEqual(sorted(first.sequence), sorted(second.sequence))
        with self.assertRaises(ValueError):
            encode_local_windows([SimpleNamespace(sequence="A" * 51)])

    def test_assembled_features_use_site_and_protein_mean_only(self):
        esm2 = np.zeros((2, 1920), dtype=np.float32)
        esm2[:, :640] = 1
        esm2[:, 640:1280] = 99
        esm2[:, 1280:] = 2
        local = np.zeros((2, 1020), dtype=np.float32)
        local[:, 1] = 3
        features = assemble_features(esm2, local)
        self.assertEqual(features.shape, (2, 2300))
        self.assertTrue(np.all(features[:, :640] == 1))
        self.assertTrue(np.all(features[:, 640:1280] == 2))
        np.testing.assert_array_equal(features[:, 1280:], local)

    def test_cache_checks_split_and_backbone_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "esm2_site_window_global.npy"
            np.save(path, np.ones((2, 1920), dtype=np.float32))
            metadata = {
                "lock_sha256": "lock", "rows": 2, "proteome_sha256": "proteome",
                "backbone": "facebook/esm2_t30_150M_UR50D",
                "revision": ESM2_REVISION, "definition": ESM2_DEFINITION,
            }
            path.with_suffix(".json").write_text(json.dumps(metadata))
            self.assertEqual(load_esm2_cache(path, "lock", "proteome", 2).shape,
                             (2, 1920))
            with self.assertRaises(ValueError):
                load_esm2_cache(path, "different", "proteome", 2)

    def test_selection_rejects_nontraining_rows(self):
        features = np.zeros((8, 2300), dtype=np.float32)
        features[:6, 0] = [0, 1, 0, 1, 0, 1]
        labels = np.array([0, 1, 0, 1, 0, 1, 1, 0])
        folds = [(np.array([0, 1, 2, 3]), np.array([4, 6]))]
        with self.assertRaises(ValueError):
            select_and_fit("logistic_regression", features, labels, 6, folds)

    def test_logistic_selection_and_refit(self):
        features = np.zeros((8, 2300), dtype=np.float32)
        features[:, 0] = [0, 1, 0, 1, 0, 1, 100, -100]
        labels = np.array([0, 1, 0, 1, 0, 1, 1, 0])
        folds = [
            (np.array([2, 3, 4, 5]), np.array([0, 1])),
            (np.array([0, 1, 4, 5]), np.array([2, 3])),
        ]
        model, selected, selection = select_and_fit(
            "logistic_regression", features, labels, 6, folds,
        )
        self.assertIn(selected, (0.01, 0.1, 1.0))
        self.assertEqual(len(selection), 3)
        self.assertTrue(all(len(entry["fold_auprc"]) == 2 for entry in selection))
        self.assertGreater(model.predict_proba(features[[1]])[0, 1],
                           model.predict_proba(features[[0]])[0, 1])


if __name__ == "__main__":
    unittest.main()
