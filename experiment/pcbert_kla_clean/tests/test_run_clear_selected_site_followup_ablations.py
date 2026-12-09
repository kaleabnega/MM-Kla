import unittest
from pathlib import Path

from pcbert_kla_clean.positional_selected_followup_ablations import FACTORIES
from run_clear_selected_site_followup_ablations import SEEDS, report_paths


class SelectedFollowupRunTests(unittest.TestCase):
    def test_four_new_variants_and_five_predefined_seeds(self):
        self.assertEqual(len(FACTORIES), 4)
        self.assertEqual(SEEDS, (42, 123, 777, 2025, 3407))
        self.assertEqual(len(FACTORIES) * len(SEEDS), 20)

    def test_reference_paths(self):
        paths = report_paths(Path("local_only"))
        self.assertEqual(paths[42], Path("local_only/seed_42/report.json"))
        self.assertEqual(set(paths), set(SEEDS))


if __name__ == "__main__":
    unittest.main()
