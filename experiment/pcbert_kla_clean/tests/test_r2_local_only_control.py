import unittest

import torch

from pcbert_kla_clean.positional_plm_site_ablations import (
    LocalOnlyNoConvolutions, NoESM2Context, NoMultiscaleConvolutions,
    SelectedSiteInputPositionalBranch,
)


class LocalOnlyControlTests(unittest.TestCase):
    def test_local_control_removes_only_context_and_convolutions(self):
        model = LocalOnlyNoConvolutions().eval()
        self.assertIsNone(model.local_scales)
        self.assertIsNone(model.global_attention)
        self.assertTrue(any(name.startswith("encoder.") for name in model.state_dict()))
        self.assertFalse(any("local_scales" in name for name in model.state_dict()))
        self.assertFalse(any("global_attention" in name for name in model.state_dict()))
        tokens = torch.randint(0, 20, (2, 51))
        proteins = torch.zeros((2, 100, 1), dtype=torch.float16)
        scores = model(tokens, proteins, torch.tensor([100, 100]),
                       torch.tensor([25, 30]))
        self.assertEqual(tuple(scores.shape), (2,))
        self.assertTrue(torch.isfinite(scores).all())

    def test_selected_alias_accepts_existing_no_convolution_checkpoint(self):
        source = NoMultiscaleConvolutions()
        selected = SelectedSiteInputPositionalBranch()
        selected.load_state_dict(source.state_dict(), strict=True)
        self.assertEqual(set(source.state_dict()), set(selected.state_dict()))
        self.assertNotEqual(set(NoESM2Context().state_dict()),
                            set(LocalOnlyNoConvolutions().state_dict()))


if __name__ == "__main__":
    unittest.main()
