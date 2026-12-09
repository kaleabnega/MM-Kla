import unittest

import torch

from pcbert_kla_clean.positional_protein_core_ablations import (
    FACTORIES, DirectESM2SiteOnly, MeanWithoutSiteOrMarker,
    SiteNeighborhoodESM2Mean,
)
from pcbert_kla_clean.positional_selected_followup_ablations import MeanProteinContext


class ProteinCoreAblationTests(unittest.TestCase):
    def setUp(self):
        self.local = torch.ones((2, 51), dtype=torch.long)
        self.proteins = torch.randn(2, 70, 8)
        self.lengths = torch.tensor([65, 70])
        self.sites = torch.tensor([20, 35])

    def test_all_variants_forward_and_backward(self):
        self.assertEqual(len(FACTORIES), 3)
        for name, factory in FACTORIES.items():
            with self.subTest(variant=name):
                model = factory(8)
                logits = model(self.local, self.proteins, self.lengths, self.sites)
                self.assertEqual(logits.shape, (2,))
                self.assertTrue(torch.isfinite(logits).all())
                logits.sum().backward()
                self.assertIsNotNone(model.encoder.weight_ih_l0.grad)
                self.assertIsNotNone(model.context_projection[1].weight.grad)

    def test_local_path_is_unchanged(self):
        reference = MeanProteinContext(8)
        for factory in FACTORIES.values():
            model = factory(8)
            self.assertEqual(type(model.residue), type(reference.residue))
            self.assertEqual(type(model.position), type(reference.position))
            self.assertEqual(type(model.encoder), type(reference.encoder))
            self.assertEqual(type(model.attention), type(reference.attention))

    def test_site_only_ignores_other_protein_tokens(self):
        model = DirectESM2SiteOnly(8).eval()
        altered = self.proteins.clone()
        altered[:, 60, :] += 100
        with torch.no_grad():
            original = model(self.local, self.proteins, self.lengths, self.sites)
            changed = model(self.local, altered, self.lengths, self.sites)
        torch.testing.assert_close(original, changed)
        self.assertIsNone(model.site_marker)
        self.assertEqual(model.classifier[0].normalized_shape, (320,))

    def test_unmarked_mean_is_invariant_to_site_index(self):
        model = MeanWithoutSiteOrMarker(8).eval()
        shifted_sites = self.sites + 1
        with torch.no_grad():
            original = model(self.local, self.proteins, self.lengths, self.sites)
            changed = model(self.local, self.proteins, self.lengths, shifted_sites)
        torch.testing.assert_close(original, changed)
        self.assertIsNone(model.site_marker)

    def test_neighborhood_mean_excludes_distant_and_padded_tokens(self):
        model = SiteNeighborhoodESM2Mean(8).eval()
        altered = self.proteins.clone()
        altered[0, 50:] += 100
        altered[1, :10] += 100
        center = torch.zeros((2, 128))
        with torch.no_grad():
            original = model.neighborhood_mean(self.proteins, self.lengths,
                                               self.sites, center)
            changed = model.neighborhood_mean(altered, self.lengths,
                                              self.sites, center)
        torch.testing.assert_close(original, changed)


if __name__ == "__main__":
    unittest.main()
