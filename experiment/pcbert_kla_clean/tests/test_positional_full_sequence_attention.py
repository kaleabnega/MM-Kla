import unittest

import torch

from pcbert_kla_clean.positional_full_sequence_attention import (
    FullSequenceAttentionPositionalBranch,
    relative_distance_bins,
)
from pcbert_kla_clean.positional_order_context_development import protein_tokens


class FullSequenceAttentionTests(unittest.TestCase):
    def test_relative_bins_mark_site_and_direction(self):
        bins = relative_distance_bins(7, torch.tensor([3]))
        self.assertEqual(bins.shape, (1, 7))
        self.assertLess(bins[0, 2], bins[0, 3])
        self.assertLess(bins[0, 3], bins[0, 4])

    def test_full_residue_context_and_padding_mask(self):
        model = FullSequenceAttentionPositionalBranch()
        protein = protein_tokens("A" * 25 + "K" + "R" * 38)
        proteins = torch.nn.utils.rnn.pad_sequence(
            [protein, protein[:51]], batch_first=True,
        )
        lengths = torch.tensor([64, 51])
        positions = torch.tensor([25, 25])
        context = model.encode_context(proteins, lengths, positions, torch.zeros(2, 128))
        self.assertEqual(context.shape, (2, 64, 64))
        mask = model.global_padding_mask(proteins, lengths, positions)
        self.assertEqual(mask.shape, (2, 64))
        self.assertFalse(mask[0].any())
        self.assertTrue(mask[1, 51:].all())

    def test_forward_and_gradients(self):
        model = FullSequenceAttentionPositionalBranch()
        local = torch.ones((2, 51), dtype=torch.long)
        protein = protein_tokens("A" * 25 + "K" + "R" * 38)
        logits = model(local, protein.repeat(2, 1), torch.tensor([64, 64]),
                       torch.tensor([25, 25]))
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertGreater(model.relative_position.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.protein_depthwise.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.global_attention.in_proj_weight.grad.abs().sum().item(), 0)

    def test_invalid_site_rejected(self):
        model = FullSequenceAttentionPositionalBranch()
        with self.assertRaises(ValueError):
            model.encode_context(torch.ones((1, 10), dtype=torch.long),
                                 torch.tensor([10]), torch.tensor([10]), torch.zeros(1, 128))


if __name__ == "__main__":
    unittest.main()
