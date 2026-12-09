import unittest

import torch

from pcbert_kla_clean.positional_mean_context_ablations import (
    ESM2Only, FACTORIES, JointlySimplified, MeanLocalContext,
    NoDirectESM2Site, NoDirectLocalCenter, NoLocalPositionEmbeddings,
    NoProteinSiteMarker, OneLayerLocalBiLSTM,
)


class MeanContextAblationTests(unittest.TestCase):
    def setUp(self):
        self.local = torch.ones((2, 51), dtype=torch.long)
        self.proteins = torch.randn(2, 7, 8)
        self.lengths = torch.tensor([5, 7])
        self.sites = torch.tensor([2, 4])

    def test_all_variants_forward_and_backward(self):
        self.assertEqual(len(FACTORIES), 8)
        for name, factory in FACTORIES.items():
            with self.subTest(variant=name):
                model = factory(8)
                logits = model(self.local, self.proteins, self.lengths, self.sites)
                self.assertEqual(logits.shape, (2,))
                self.assertTrue(torch.isfinite(logits).all())
                logits.sum().backward()
                self.assertGreater(model.classifier[-1].weight.grad.abs().sum().item(), 0)

    def test_removed_components_and_dimensions(self):
        self.assertIsNone(ESM2Only(8).encoder)
        self.assertIsNone(ESM2Only(8).residue)
        self.assertEqual(ESM2Only(8).classifier[0].normalized_shape, (128,))
        self.assertEqual(NoDirectLocalCenter(8).classifier[0].normalized_shape, (256,))
        self.assertEqual(OneLayerLocalBiLSTM(8).encoder.num_layers, 1)
        self.assertEqual(NoDirectESM2Site(8).classifier[0].normalized_shape, (320,))
        self.assertIsNone(MeanLocalContext(8).attention)
        self.assertIsNone(NoProteinSiteMarker(8).site_marker)
        self.assertIsNone(JointlySimplified(8).attention)
        self.assertIsNone(JointlySimplified(8).site_marker)
        self.assertEqual(JointlySimplified(8).classifier[0].normalized_shape, (320,))
        self.assertIsNone(NoLocalPositionEmbeddings(8).position)

    def test_esm2_only_ignores_local_window(self):
        model = ESM2Only(8).eval()
        changed = self.local.clone()
        changed[:, 0] = 3
        with torch.no_grad():
            first = model(self.local, self.proteins, self.lengths, self.sites)
            second = model(changed, self.proteins, self.lengths, self.sites)
        torch.testing.assert_close(first, second)

    def test_protein_mean_masks_padding(self):
        model = NoDirectESM2Site(8).eval()
        altered = self.proteins.clone()
        altered[0, 5:] += 100
        with torch.no_grad():
            first = model(self.local, self.proteins, self.lengths, self.sites)
            second = model(self.local, altered, self.lengths, self.sites)
        torch.testing.assert_close(first, second)


if __name__ == "__main__":
    unittest.main()
