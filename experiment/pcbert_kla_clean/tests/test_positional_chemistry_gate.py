import unittest

import torch

from pcbert_kla_clean.positional_chemistry_gate import (
    ChemistryGatedMultiscalePositionalBranch,
)
from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)
from pcbert_kla_clean.positional_order_context_development import protein_tokens
from pcbert_kla_clean.stacked_development import AA_TO_ID


class ChemistryGateTests(unittest.TestCase):
    def test_property_lookup_and_site_offsets(self):
        model = ChemistryGatedMultiscalePositionalBranch()
        properties = model.residue_properties
        self.assertLess(properties[AA_TO_ID["D"], 1].item(), 0)
        self.assertGreater(properties[AA_TO_ID["K"], 1].item(), 0)
        self.assertGreater(properties[AA_TO_ID["I"], 0].item(), 0)
        self.assertLess(properties[AA_TO_ID["R"], 0].item(), 0)
        self.assertEqual(model.relative_offsets[25].item(), 0)
        self.assertEqual(model.relative_offsets[0].item(), -1)
        self.assertEqual(model.relative_offsets[50].item(), 1)

    def test_zero_initialized_gate_matches_control_in_eval_mode(self):
        control = MultiscaleLocalOrderContextPositionalBranch().eval()
        candidate = ChemistryGatedMultiscalePositionalBranch().eval()
        candidate.load_state_dict(control.state_dict(), strict=False)
        tokens = torch.randint(0, 20, (3, 51))
        tokens[:, 25] = AA_TO_ID["K"]
        torch.testing.assert_close(candidate.encode_local(tokens), control.encode_local(tokens))

    def test_gate_and_convolutions_receive_gradients(self):
        model = ChemistryGatedMultiscalePositionalBranch()
        local = torch.randint(0, 20, (2, 51))
        local[:, 25] = AA_TO_ID["K"]
        protein = protein_tokens("A" * 25 + "K" + "R" * 38)
        logits = model(local, protein.repeat(2, 1), torch.tensor([64, 64]),
                       torch.tensor([25, 25]))
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertGreater(model.chemistry_gate.weight.grad.abs().sum().item(), 0)
        for layer in model.local_scales:
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
