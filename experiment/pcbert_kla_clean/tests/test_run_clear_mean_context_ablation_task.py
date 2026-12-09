import unittest

from pcbert_kla_clean.positional_mean_context_ablations import FACTORIES
from run_clear_mean_context_ablation_task import SEEDS


class MeanContextAblationTaskTests(unittest.TestCase):
    def test_array_matches_variant_count_and_seeds(self):
        self.assertEqual(tuple(FACTORIES), (
            "esm2_only", "no_direct_local_center", "one_layer_local_bilstm",
            "no_direct_esm2_site", "mean_local_context", "no_protein_site_marker",
            "jointly_simplified", "no_local_position_embeddings",
        ))
        self.assertEqual(SEEDS, (42, 123, 777, 2025, 3407))
        self.assertEqual(len(FACTORIES) * len(SEEDS), 40)


if __name__ == "__main__":
    unittest.main()
