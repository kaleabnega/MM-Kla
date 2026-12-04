import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_clear_conventional_baselines import assemble_features, cached_array, select_and_fit


class ConventionalBaselineTests(unittest.TestCase):
    def test_feature_families_remain_aligned(self):
        esm2 = np.ones((4, 1920), dtype=np.float32)
        protbert = np.full((4, 1024), 2, dtype=np.float32)
        handcrafted = np.concatenate((np.full((4, 27), 3),
                                       np.full((4, 1600), 4)), axis=1)
        features = assemble_features(esm2, protbert, handcrafted)
        self.assertEqual(features["protbert_all"].shape, (4, 2651))
        np.testing.assert_array_equal(features["protbert_all"][:, :1024], protbert)
        self.assertTrue(np.all(features["protbert_all"][:, 1024:1051] == 3))
        self.assertTrue(np.all(features["protbert_all"][:, 1051:] == 4))

    def test_cache_rejects_changed_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.npy"
            metadata = {"rows": 3, "revision": "locked"}
            expected = np.ones((3, 2), dtype=np.float32)
            np.testing.assert_array_equal(cached_array(path, metadata, lambda: expected), expected)
            np.testing.assert_array_equal(cached_array(path, metadata, lambda: None), expected)
            with self.assertRaises(ValueError):
                cached_array(path, {"rows": 3, "revision": "changed"}, lambda: None)

    def test_logistic_selection_uses_training_rows(self):
        features = np.array([[0.0], [0.1], [1.0], [1.1],
                             [0.2], [0.3], [0.9], [1.2],
                             [99.0], [99.0]], dtype=np.float32)
        labels = np.array([0, 0, 1, 1, 0, 0, 1, 1, 1, 1])
        model, setting, grid = select_and_fit(
            "logistic_regression", features, labels,
            np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7]), 8,
        )
        self.assertEqual(len(grid), 3)
        self.assertIn(setting, (0.01, 0.1, 1.0))
        self.assertGreater(model.predict_proba([[1.0]])[0, 1],
                           model.predict_proba([[0.0]])[0, 1])


if __name__ == "__main__":
    unittest.main()
