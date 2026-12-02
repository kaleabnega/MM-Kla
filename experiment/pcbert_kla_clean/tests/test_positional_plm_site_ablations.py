import unittest

import torch

from pcbert_kla_clean.positional_plm_site_ablations import (
    JointlySimplifiedSiteInput, NoESM2Context, NoGlobalAttention,
    NoMultiscaleConvolutions, SelectedSiteInputPositionalBranch,
)


class SiteAblationTests(unittest.TestCase):
    def setUp(self):
        self.local = torch.ones((2, 51), dtype=torch.long)
        self.proteins = torch.randn(2, 7, 8)
        self.lengths = torch.tensor([5, 7])
        self.sites = torch.tensor([2, 4])

    def test_all_variants_forward_and_backward(self):
        for factory in (
            lambda: NoGlobalAttention(embedding_dim=8),
            NoESM2Context,
            lambda: NoMultiscaleConvolutions(embedding_dim=8),
            lambda: JointlySimplifiedSiteInput(embedding_dim=8),
        ):
            with self.subTest(factory=factory):
                model = factory()
                logits = model(self.local, self.proteins, self.lengths, self.sites)
                self.assertEqual(logits.shape, (2,))
                self.assertTrue(torch.isfinite(logits).all())
                logits.sum().backward()
                self.assertGreater(model.classifier[-1].weight.grad.abs().sum().item(), 0)

    def test_removed_components_have_no_parameters(self):
        self.assertFalse(any("global_attention" in key for key, _ in
                             NoGlobalAttention(8).named_parameters()))
        self.assertFalse(any("context_projection" in key or "global_attention" in key
                             for key, _ in NoESM2Context().named_parameters()))
        self.assertFalse(any("local_scales" in key or "local_projection" in key
                             for key, _ in NoMultiscaleConvolutions(8).named_parameters()))
        self.assertFalse(any("encoder" in key or "attention" in key or "local_scales" in key
                             for key, _ in JointlySimplifiedSiteInput(8).named_parameters()))

    def test_no_esm2_model_ignores_protein_bank(self):
        model = NoESM2Context().eval()
        with torch.no_grad():
            first = model(self.local, self.proteins, self.lengths, self.sites)
            second = model(self.local, self.proteins * 100, self.lengths, self.sites)
        torch.testing.assert_close(first, second)

    def test_site_only_models_ignore_non_site_esm2_states(self):
        for factory in (NoGlobalAttention, JointlySimplifiedSiteInput):
            with self.subTest(factory=factory):
                model = factory(8).eval()
                altered = self.proteins.clone()
                altered[:, 0] += 100
                with torch.no_grad():
                    first = model(self.local, self.proteins, self.lengths, self.sites)
                    second = model(self.local, altered, self.lengths, self.sites)
                torch.testing.assert_close(first, second)

    def test_selected_model_is_checkpoint_compatible_with_ablation(self):
        ablation = NoMultiscaleConvolutions(8).eval()
        selected = SelectedSiteInputPositionalBranch(8).eval()
        selected.load_state_dict(ablation.state_dict(), strict=True)
        with torch.no_grad():
            expected = ablation(self.local, self.proteins, self.lengths, self.sites)
            actual = selected(self.local, self.proteins, self.lengths, self.sites)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
