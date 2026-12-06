"""Checks for exhaustive centered and shifted window similarity."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_window_similarity import score_similarity, verify_similarity  # noqa: E402


class WindowSimilarityTests(unittest.TestCase):
    def test_exact_centered_and_shifted_match(self) -> None:
        first = np.arange(51, dtype=np.int64) % 20
        second = np.full(51, 7, dtype=np.int64)
        train = np.stack((first, second))
        shifted = np.concatenate((np.array([19]), first[:-1]))
        queries = np.stack((first, shifted))
        values = score_similarity(train, queries, torch.device("cpu"), chunk_size=1)
        verify_similarity(train, queries, values)
        self.assertEqual(int(values["aligned_matches"][0]), 51)
        self.assertEqual(float(values["local_identity"][1]), 1.0)
        self.assertEqual(int(values["local_shift"][1]), 1)
        self.assertEqual(int(values["local_overlap"][1]), 50)

    def test_invalid_width(self) -> None:
        with self.assertRaisesRegex(ValueError, "51-residue"):
            score_similarity(np.zeros((2, 50), dtype=np.int64),
                             np.zeros((1, 51), dtype=np.int64), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
