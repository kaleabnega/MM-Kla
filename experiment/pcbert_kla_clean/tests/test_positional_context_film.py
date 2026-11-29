import unittest

import torch

from pcbert_kla_clean.positional_context_film import (
    ProteinConditionedMultiscalePositionalBranch,
)
from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)
from pcbert_kla_clean.positional_order_context_development import protein_tokens


class ProteinContextFiLMTests(unittest.TestCase):
    @staticmethod
    def example_batch():
        local = torch.ones((2, 51), dtype=torch.long)
        protein = protein_tokens("A" * 25 + "K" + "R" * 38)
        return local, protein.repeat(2, 1), torch.tensor([64, 64]), torch.tensor([25, 25])

    def test_zero_initialization_matches_existing_model(self):
        torch.manual_seed(31)
        original = MultiscaleLocalOrderContextPositionalBranch().eval()
        torch.manual_seed(31)
        conditioned = ProteinConditionedMultiscalePositionalBranch().eval()
        batch = self.example_batch()
        with torch.no_grad():
            expected = original(*batch)
            actual = conditioned(*batch)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_conditioner_and_existing_paths_receive_gradients(self):
        model = ProteinConditionedMultiscalePositionalBranch()
        logits = model(*self.example_batch())
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertGreater(model.context_film.weight.grad.abs().sum().item(), 0)
        for layer in model.local_scales:
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.protein_depthwise.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.global_attention.in_proj_weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
