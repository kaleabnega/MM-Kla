import unittest

import torch

from pcbert_kla_clean.positional_motif_context import MotifContextPositionalBranch
from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)
from pcbert_kla_clean.positional_order_context_development import protein_tokens


class MotifContextTests(unittest.TestCase):
    def test_zero_initialized_query_matches_multiscale_model(self):
        torch.manual_seed(9)
        control = MultiscaleLocalOrderContextPositionalBranch().eval()
        variant = MotifContextPositionalBranch().eval()
        variant.load_state_dict(control.state_dict(), strict=False)
        local = torch.ones((2, 51), dtype=torch.long)
        protein = protein_tokens("A" * 25 + "K" + "R" * 38).repeat(2, 1)
        lengths = torch.tensor([64, 64])
        positions = torch.tensor([25, 25])
        with torch.no_grad():
            expected = control(local, protein, lengths, positions)
            observed = variant(local, protein, lengths, positions)
        torch.testing.assert_close(observed, expected)

    def test_local_context_can_change_query(self):
        model = MotifContextPositionalBranch()
        with torch.no_grad():
            model.local_query.weight[:, 0] = 1
        center = torch.zeros((2, 128))
        context = torch.zeros((2, 128))
        context[1, 0] = 2
        query = model.make_global_query(center, context)
        self.assertFalse(torch.allclose(query[0], query[1]))

    def test_query_projection_receives_gradient(self):
        model = MotifContextPositionalBranch()
        local = torch.ones((2, 51), dtype=torch.long)
        protein = protein_tokens("A" * 25 + "K" + "R" * 38).repeat(2, 1)
        logits = model(local, protein, torch.tensor([64, 64]), torch.tensor([25, 25]))
        logits.sum().backward()
        self.assertTrue(torch.isfinite(logits).all())
        self.assertIsNotNone(model.local_query.weight.grad)
        self.assertGreater(model.local_query.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
