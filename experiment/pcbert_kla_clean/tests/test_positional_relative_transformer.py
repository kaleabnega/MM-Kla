import unittest

import torch

from pcbert_kla_clean.positional_order_context_development import protein_tokens
from pcbert_kla_clean.positional_relative_transformer import (
    RelativeTransformerEncoder, RelativeTransformerMultiscalePositionalBranch,
)


class RelativeTransformerTests(unittest.TestCase):
    def test_single_model_forward_and_gradients(self):
        model = RelativeTransformerMultiscalePositionalBranch()
        local = torch.ones((2, 51), dtype=torch.long)
        protein = protein_tokens("A" * 25 + "K" + "R" * 38)
        logits = model(local, protein.repeat(2, 1), torch.tensor([64, 64]),
                       torch.tensor([25, 25]))
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        for block in model.encoder.blocks:
            self.assertGreater(block.relative_bias.grad.abs().sum().item(), 0)
        for layer in model.local_scales:
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.protein_depthwise.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.global_attention.in_proj_weight.grad.abs().sum().item(), 0)

    def test_local_window_length_is_fixed(self):
        encoder = RelativeTransformerEncoder()
        with self.assertRaises(ValueError):
            encoder(torch.zeros(2, 50, 64))


if __name__ == "__main__":
    unittest.main()
