import unittest
from pathlib import Path

from pcbert_kla_clean.positional_selected_ablations import FACTORIES
from run_clear_selected_site_ablations import SEEDS, reference_paths


class SelectedAblationRunTests(unittest.TestCase):
    def test_five_variants_and_predefined_seeds(self):
        self.assertEqual(len(FACTORIES), 5)
        self.assertEqual(SEEDS, (42, 123, 777, 2025, 3407))
        self.assertEqual(len(FACTORIES) * len(SEEDS), 25)

    def test_reference_paths_reuse_selected_model_reports(self):
        paths = reference_paths(Path("selected"))
        self.assertEqual(paths[42], Path("selected/seed_42/report.json"))
        self.assertEqual(set(paths), set(SEEDS))


if __name__ == "__main__":
    unittest.main()
