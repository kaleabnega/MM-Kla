import unittest

import torch

from pcbert_kla_clean.positional_plm_global import PLMGlobalMultiscalePositionalBranch
from pcbert_kla_clean.positional_plm_site_skip import PLMSiteSkipPositionalBranch


class PLMSiteSkipTests(unittest.TestCase):
    def test_shared_path_and_only_classifier_width_changes(self):
        torch.manual_seed(123)
        control = PLMGlobalMultiscalePositionalBranch(embedding_dim=8)
        torch.manual_seed(123)
        candidate = PLMSiteSkipPositionalBranch(embedding_dim=8)
        for name, parameter in control.named_parameters():
            if not name.startswith("classifier."):
                torch.testing.assert_close(parameter, dict(candidate.named_parameters())[name])
        self.assertEqual(control.classifier[0].normalized_shape, (320,))
        self.assertEqual(candidate.classifier[0].normalized_shape, (384,))

    def test_forward_and_site_path_gradient(self):
        model = PLMSiteSkipPositionalBranch(embedding_dim=8)
        local = torch.ones((2, 51), dtype=torch.long)
        proteins = torch.randn(2, 7, 8)
        logits = model(local, proteins, torch.tensor([5, 7]), torch.tensor([2, 4]))
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertGreater(model.classifier[1].weight.grad[:, -64:].abs().sum().item(), 0)
        self.assertGreater(model.context_projection[1].weight.grad.abs().sum().item(), 0)

    def test_padding_is_ignored(self):
        model = PLMSiteSkipPositionalBranch(embedding_dim=8).eval()
        local = torch.ones((1, 51), dtype=torch.long)
        protein = torch.randn(1, 7, 8)
        with torch.no_grad():
            before = model(local, protein, torch.tensor([5]), torch.tensor([2]))
            protein[:, 5:] = torch.randn_like(protein[:, 5:]) * 100
            after = model(local, protein, torch.tensor([5]), torch.tensor([2]))
        torch.testing.assert_close(before, after)


if __name__ == "__main__":
    unittest.main()
