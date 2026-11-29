import unittest
from types import SimpleNamespace

import torch
from torch import nn

from pcbert_kla_clean.positional_order_context_development import protein_tokens
from pcbert_kla_clean.positional_plm_lora_local import (
    TrainablePLMMultiscalePositionalBranch, make_optimizer,
)


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 16)

    def forward(self, input_ids):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class TrainablePLMLocalTests(unittest.TestCase):
    def test_forward_backward_and_learning_rate_groups(self):
        model = TrainablePLMMultiscalePositionalBranch(FakeBackbone(), hidden_size=16)
        optimizer = make_optimizer(model)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [1e-4, 1e-3])
        local = torch.ones((2, 53), dtype=torch.long)
        protein = protein_tokens("A" * 25 + "K" + "R" * 38)
        logits = model(local, protein.repeat(2, 1), torch.tensor([64, 64]),
                       torch.tensor([25, 25]))
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertGreater(model.backbone.embedding.weight.grad.abs().sum().item(), 0)
        for layer in model.local_scales:
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.protein_depthwise.weight.grad.abs().sum().item(), 0)

    def test_unaligned_tokens_rejected(self):
        model = TrainablePLMMultiscalePositionalBranch(FakeBackbone(), hidden_size=16)
        with self.assertRaises(ValueError):
            model.encode_local(torch.ones((1, 52), dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
