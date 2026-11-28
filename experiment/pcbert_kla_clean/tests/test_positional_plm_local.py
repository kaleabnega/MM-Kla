import unittest

import torch

from pcbert_kla_clean.positional_plm_local import (
    PLMLocalOrderContextPositionalBranch,
    chunk_starts,
    site_features,
    stitch_embeddings,
)


class PositionalPLMLocalTests(unittest.TestCase):
    def test_chunk_starts_cover_protein(self):
        self.assertEqual(chunk_starts(50), [0])
        self.assertEqual(chunk_starts(1000), [0])
        self.assertEqual(chunk_starts(1001), [0, 1])
        self.assertEqual(chunk_starts(1800), [0, 800])
        self.assertEqual(chunk_starts(2500), [0, 900, 1500])

    def test_stitch_prefers_chunk_interior(self):
        def encode(chunk):
            return torch.arange(len(chunk), dtype=torch.float32)[:, None]

        output = stitch_embeddings("A" * 11, encode, 1, chunk_size=6, overlap=2)
        self.assertEqual(output[:, 0].tolist(), [0, 1, 2, 3, 4, 1, 2, 3, 3, 4, 5])

    def test_sites_are_in_manifest_order(self):
        from types import SimpleNamespace

        sequence = "A" * 25 + "K" + "A" * 50 + "K" + "A" * 25
        records = [SimpleNamespace(name="p", position=77, sequence=sequence[51:102]),
                   SimpleNamespace(name="p", position=26, sequence=sequence[:51])]
        calls = []

        def encode(protein):
            calls.append(protein)
            return torch.arange(len(protein), dtype=torch.float16)[:, None]

        result = site_features(records, {"p": sequence}, encode, 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result[0, 0, 0].item(), 51)
        self.assertEqual(result[1, 0, 0].item(), 0)

    def test_forward_uses_float_embeddings(self):
        model = PLMLocalOrderContextPositionalBranch(8)
        local = torch.randn(2, 51, 8, dtype=torch.float16)
        proteins = torch.randint(1, 20, (2, 70))
        lengths = torch.tensor([70, 70])
        positions = torch.tensor([35, 35])
        with torch.no_grad():
            logits = model(local, proteins, lengths, positions)
        self.assertEqual(tuple(logits.shape), (2,))
        self.assertTrue(torch.isfinite(logits).all())
        with self.assertRaises(ValueError):
            model.encode_local(local[:, :50])


if __name__ == "__main__":
    unittest.main()
