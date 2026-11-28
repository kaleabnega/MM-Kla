"""Frozen protein-language-model residue inputs for the positional predictor."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)


class PLMLocalOrderContextPositionalBranch(MultiscaleLocalOrderContextPositionalBranch):
    """Keep the positional network, replacing its local residue lookup only."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        self.residue = nn.Sequential(nn.LayerNorm(embedding_dim), nn.Linear(embedding_dim, 64))

    def encode_local(self, local_tokens: torch.Tensor) -> torch.Tensor:
        if local_tokens.ndim != 3 or local_tokens.shape[1:] != (51, self.residue[0].normalized_shape[0]):
            raise ValueError("Expected [batch, 51, embedding_dim] residue embeddings")
        return super().encode_local(local_tokens.float())


def chunk_starts(length: int, chunk_size: int = 1000, overlap: int = 100) -> list[int]:
    if length < 1 or chunk_size < 51 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid protein length or chunk configuration")
    if length <= chunk_size:
        return [0]
    starts = list(range(0, length - chunk_size + 1, chunk_size - overlap))
    final = length - chunk_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def stitch_embeddings(sequence: str, encode_chunk, embedding_dim: int,
                      chunk_size: int = 1000, overlap: int = 100) -> torch.Tensor:
    """Select the most centrally contextualized chunk value at each residue."""
    result = torch.empty((len(sequence), embedding_dim), dtype=torch.float16)
    best_margin = torch.full((len(sequence),), -1, dtype=torch.int32)
    for start in chunk_starts(len(sequence), chunk_size, overlap):
        chunk = sequence[start:start + chunk_size]
        encoded = encode_chunk(chunk)
        if encoded.shape != (len(chunk), embedding_dim) or not torch.isfinite(encoded).all():
            raise ValueError("Invalid language-model residue embeddings")
        end = start + len(chunk)
        offset = torch.arange(len(chunk), dtype=torch.int32)
        margin = torch.minimum(offset, len(chunk) - 1 - offset)
        replace = margin > best_margin[start:end]
        result[start:end][replace] = encoded[replace].to(dtype=torch.float16, device="cpu")
        best_margin[start:end][replace] = margin[replace]
    if (best_margin < 0).any():
        raise ValueError("Protein chunks did not cover all residues")
    return result


def site_features(records, proteins: dict[str, str], encode_protein,
                  embedding_dim: int) -> torch.Tensor:
    """Assemble 51-residue features in manifest order, encoding each protein once."""
    features = torch.empty((len(records), 51, embedding_dim), dtype=torch.float16)
    by_accession: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        by_accession.setdefault(record.name, []).append(index)
    for accession, indices in by_accession.items():
        sequence = proteins[accession]
        embedded = encode_protein(sequence)
        if embedded.shape != (len(sequence), embedding_dim):
            raise ValueError("Protein embedding shape mismatch")
        for index in indices:
            record = records[index]
            start = record.position - 26
            if start < 0 or sequence[start:start + 51] != record.sequence:
                raise ValueError(f"Site window mismatch: {accession}:{record.position}")
            features[index] = embedded[start:start + 51]
    return features
