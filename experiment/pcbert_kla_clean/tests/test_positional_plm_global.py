import unittest

import torch

from pcbert_kla_clean.positional_plm_global import PLMGlobalMultiscalePositionalBranch
from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)


class PLMGlobalTests(unittest.TestCase):
    def test_local_path_is_unchanged(self):
        torch.manual_seed(123)
        control = MultiscaleLocalOrderContextPositionalBranch().eval()
        torch.manual_seed(123)
        candidate = PLMGlobalMultiscalePositionalBranch(embedding_dim=8).eval()
        local = torch.randint(0, 20, (2, 51))
        torch.testing.assert_close(control.encode_local(local), candidate.encode_local(local))
        for control_filter, candidate_filter in zip(control.local_scales, candidate.local_scales):
            torch.testing.assert_close(control_filter.weight, candidate_filter.weight)
        for control_param, candidate_param in zip(control.encoder.parameters(),
                                                  candidate.encoder.parameters()):
            torch.testing.assert_close(control_param, candidate_param)

    def test_mask_excludes_padding_and_target_is_marked(self):
        model = PLMGlobalMultiscalePositionalBranch(embedding_dim=8).eval()
        proteins = torch.randn(2, 7, 8)
        lengths = torch.tensor([5, 7])
        sites = torch.tensor([2, 4])
        mask = model.global_padding_mask(proteins, lengths, sites)
        self.assertEqual(mask.tolist(), [[False] * 5 + [True] * 2, [False] * 7])
        context = model.encode_context(proteins, lengths, sites, torch.zeros(2, 128))
        self.assertEqual(context.shape, (2, 7, 64))
        with self.assertRaises(ValueError):
            model.encode_context(proteins, lengths, torch.tensor([5, 4]),
                                 torch.zeros(2, 128))

    def test_forward_and_context_gradients(self):
        model = PLMGlobalMultiscalePositionalBranch(embedding_dim=8)
        local = torch.ones((2, 51), dtype=torch.long)
        proteins = torch.randn(2, 7, 8)
        logits = model(local, proteins, torch.tensor([5, 7]), torch.tensor([2, 4]))
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertGreater(model.context_projection[1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.local_scales[0].weight.grad.abs().sum().item(), 0)

    def test_padded_residues_do_not_change_prediction(self):
        model = PLMGlobalMultiscalePositionalBranch(embedding_dim=8).eval()
        local = torch.ones((1, 51), dtype=torch.long)
        protein = torch.randn(1, 7, 8)
        length = torch.tensor([5])
        site = torch.tensor([2])
        with torch.no_grad():
            before = model(local, protein, length, site)
            protein[:, 5:] = torch.randn_like(protein[:, 5:]) * 100
            after = model(local, protein, length, site)
        torch.testing.assert_close(before, after)


if __name__ == "__main__":
    unittest.main()
