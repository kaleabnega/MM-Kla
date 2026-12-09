import unittest

import torch

from pcbert_kla_clean.positional_local_core_ablations import (
    FACTORIES, LocalCompositionOnly, MaskedLocalFlanks,
    NoLocalBiLSTM, NoLocalRefinements, transform_local_tokens,
)


class LocalCoreAblationTests(unittest.TestCase):
    def setUp(self):
        self.local = torch.arange(51).remainder(20).repeat(2, 1)
        self.proteins = torch.randn(2, 7, 8)
        self.lengths = torch.tensor([5, 7])
        self.sites = torch.tensor([2, 4])

    def test_all_variants_forward_and_backward(self):
        self.assertEqual(len(FACTORIES), 5)
        for name, factory in FACTORIES.items():
            with self.subTest(variant=name):
                model = factory(8)
                local = transform_local_tokens(self.local, name)
                logits = model(local, self.proteins, self.lengths, self.sites)
                self.assertEqual(logits.shape, (2,))
                self.assertTrue(torch.isfinite(logits).all())
                logits.sum().backward()
                self.assertGreater(model.classifier[-1].weight.grad.abs().sum().item(), 0)
                self.assertIsNotNone(model.context_projection[1].weight.grad)
                self.assertIsNotNone(model.residue.weight.grad)

    def test_transform_masks_only_flanks(self):
        original = self.local.clone()
        masked = transform_local_tokens(self.local, "masked_local_flanks")
        self.assertTrue(torch.all(masked[:, :25] == 20))
        self.assertTrue(torch.all(masked[:, 26:] == 20))
        torch.testing.assert_close(masked[:, 25], original[:, 25])
        torch.testing.assert_close(self.local, original)
        self.assertEqual(MaskedLocalFlanks(8).residue.num_embeddings, 21)

    def test_shuffle_preserves_center_and_flank_composition(self):
        shuffled = transform_local_tokens(self.local, "shuffled_local_flanks")
        torch.testing.assert_close(shuffled[:, 25], self.local[:, 25])
        for row in range(len(self.local)):
            before = torch.cat((self.local[row, :25], self.local[row, 26:]))
            after = torch.cat((shuffled[row, :25], shuffled[row, 26:]))
            torch.testing.assert_close(before.sort().values, after.sort().values)
        torch.testing.assert_close(shuffled, transform_local_tokens(self.local, "shuffled_local_flanks"))
        self.assertFalse(torch.equal(shuffled, self.local))

    def test_joint_variants_remove_intended_components(self):
        self.assertNotIsInstance(NoLocalBiLSTM(8).encoder, torch.nn.LSTM)
        joint = NoLocalRefinements(8)
        self.assertIsNone(joint.attention)
        self.assertIsNone(joint.position)
        self.assertEqual(joint.classifier[0].normalized_shape, (256,))
        composition = LocalCompositionOnly(8)
        self.assertNotIsInstance(composition.encoder, torch.nn.LSTM)
        self.assertIsNone(composition.position)


if __name__ == "__main__":
    unittest.main()
