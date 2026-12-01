import unittest

import torch

from pcbert_kla_clean.positional_full_channel import FullChannelMultiscalePositionalBranch
from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)
from pcbert_kla_clean.positional_order_context_development import protein_tokens


class FullChannelTests(unittest.TestCase):
    def test_only_local_filter_type_changes(self):
        torch.manual_seed(123)
        control = MultiscaleLocalOrderContextPositionalBranch()
        torch.manual_seed(123)
        candidate = FullChannelMultiscalePositionalBranch()
        self.assertEqual([layer.kernel_size[0] for layer in candidate.local_scales], [3, 5, 9])
        self.assertTrue(all(layer.groups == 1 for layer in candidate.local_scales))
        self.assertTrue(all(layer.groups == 64 for layer in control.local_scales))
        control_state = control.state_dict()
        candidate_state = candidate.state_dict()
        self.assertEqual(control_state.keys(), candidate_state.keys())
        for name in control_state:
            if not name.startswith("local_scales."):
                torch.testing.assert_close(control_state[name], candidate_state[name])

    def test_forward_and_gradients(self):
        model = FullChannelMultiscalePositionalBranch()
        local = torch.ones((2, 51), dtype=torch.long)
        protein = protein_tokens("A" * 25 + "K" + "R" * 38)
        logits = model(local, protein.repeat(2, 1), torch.tensor([64, 64]),
                       torch.tensor([25, 25]))
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        for layer in model.local_scales:
            self.assertIsNotNone(layer.weight.grad)
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
