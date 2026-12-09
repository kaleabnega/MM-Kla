import unittest

import torch

from pcbert_kla_clean.positional_selected_followup_ablations import (
    FACTORIES, MeanProteinContext, NoDirectLocalSiteState,
    NoDirectSiteMeanLocal, NoProteinSiteMarker,
)


class SelectedFollowupAblationTests(unittest.TestCase):
    def setUp(self):
        self.local = torch.ones((2, 51), dtype=torch.long)
        self.proteins = torch.randn(2, 7, 8)
        self.lengths = torch.tensor([5, 7])
        self.sites = torch.tensor([2, 4])

    def test_all_variants_forward_and_backward(self):
        self.assertEqual(len(FACTORIES), 4)
        for name, factory in FACTORIES.items():
            with self.subTest(variant=name):
                model = factory(8)
                logits = model(self.local, self.proteins, self.lengths, self.sites)
                self.assertEqual(logits.shape, (2,))
                self.assertTrue(torch.isfinite(logits).all())
                logits.sum().backward()
                self.assertGreater(model.classifier[-1].weight.grad.abs().sum().item(), 0)

    def test_removed_parameters(self):
        self.assertIsNone(MeanProteinContext(8).global_attention)
        self.assertIsNone(MeanProteinContext(8).global_query)
        self.assertIsNone(NoProteinSiteMarker(8).site_marker)
        self.assertEqual(NoDirectLocalSiteState(8).classifier[0].normalized_shape, (256,))
        self.assertIsNone(NoDirectSiteMeanLocal(8).attention)
        self.assertEqual(NoDirectSiteMeanLocal(8).classifier[0].normalized_shape, (320,))

    def test_mean_context_masks_padding(self):
        model = MeanProteinContext(8).eval()
        altered = self.proteins.clone()
        altered[0, 5:] += 100
        with torch.no_grad():
            first = model(self.local, self.proteins, self.lengths, self.sites)
            second = model(self.local, altered, self.lengths, self.sites)
        torch.testing.assert_close(first, second)

    def test_global_tokens_have_no_site_marker(self):
        model = NoProteinSiteMarker(8).eval()
        center = torch.randn(2, 128)
        with torch.no_grad():
            first = model.encode_context(self.proteins, self.lengths, self.sites, center)
            second = model.encode_context(self.proteins, self.lengths,
                                          torch.tensor([3, 5]), center)
        torch.testing.assert_close(first, second)


if __name__ == "__main__":
    unittest.main()
