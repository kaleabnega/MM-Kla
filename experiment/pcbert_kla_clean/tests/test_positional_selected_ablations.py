import unittest

import torch

from pcbert_kla_clean.positional_selected_ablations import (
    FACTORIES, MeanLocalPooling, NoDirectSiteInput, NoGlobalAttentionSelected,
    NoLocalPositionEmbeddings, OneLayerBiLSTM,
)
from pcbert_kla_clean.positional_plm_site_ablations import SelectedSiteInputPositionalBranch


class SelectedSiteAblationTests(unittest.TestCase):
    def setUp(self):
        self.local = torch.ones((2, 51), dtype=torch.long)
        self.proteins = torch.randn(2, 7, 8)
        self.lengths = torch.tensor([5, 7])
        self.sites = torch.tensor([2, 4])

    def test_all_five_variants_forward_and_backward(self):
        self.assertEqual(len(FACTORIES), 5)
        for name, factory in FACTORIES.items():
            with self.subTest(variant=name):
                model = factory(8)
                self.assertFalse(any("local_scales" in key for key, _ in
                                     model.named_parameters()))
                logits = model(self.local, self.proteins, self.lengths, self.sites)
                self.assertEqual(logits.shape, (2,))
                self.assertTrue(torch.isfinite(logits).all())
                logits.sum().backward()
                self.assertGreater(model.classifier[-1].weight.grad.abs().sum().item(), 0)

    def test_removed_parameters_and_dimensions(self):
        self.assertEqual(NoDirectSiteInput(8).classifier[0].normalized_shape, (320,))
        self.assertEqual(NoGlobalAttentionSelected(8).classifier[0].normalized_shape, (320,))
        self.assertIsNone(NoGlobalAttentionSelected(8).global_attention)
        self.assertIsNone(MeanLocalPooling(8).attention)
        self.assertIsNone(NoLocalPositionEmbeddings(8).position)
        self.assertEqual(OneLayerBiLSTM(8).encoder.num_layers, 1)
        self.assertEqual(SelectedSiteInputPositionalBranch(8).encoder.num_layers, 2)

    def test_global_attention_removal_uses_only_candidate_esm2_state(self):
        model = NoGlobalAttentionSelected(8).eval()
        altered = self.proteins.clone()
        altered[:, 0] += 100
        with torch.no_grad():
            first = model(self.local, self.proteins, self.lengths, self.sites)
            second = model(self.local, altered, self.lengths, self.sites)
        torch.testing.assert_close(first, second)

    def test_mean_pooling_keeps_direct_lysine_and_global_context(self):
        model = MeanLocalPooling(8)
        self.assertEqual(model.classifier[0].normalized_shape, (384,))
        self.assertIsNotNone(model.global_attention)
        self.assertIsNotNone(model.context_projection)


if __name__ == "__main__":
    unittest.main()
