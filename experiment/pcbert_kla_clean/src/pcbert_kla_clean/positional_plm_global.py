"""Residue-level pretrained full-protein context for the positional predictor."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)


class PLMGlobalMultiscalePositionalBranch(MultiscaleLocalOrderContextPositionalBranch):
    """Keep the local predictor and attend to frozen full-protein PLM states."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        self.embedding_dim = embedding_dim
        self.protein_residue = None
        self.protein_depthwise = None
        self.protein_pointwise = None
        self.global_position = None
        self.context_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim), nn.Linear(embedding_dim, 64), nn.GELU(),
        )

    def encode_context(self, proteins: torch.Tensor, lengths: torch.Tensor,
                       site_positions: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        if proteins.ndim != 3 or proteins.shape[-1] != self.embedding_dim:
            raise ValueError("Expected full-protein residue embeddings")
        if (torch.any(lengths < 1) or torch.any(lengths > proteins.shape[1]) or
                torch.any(site_positions < 0) or torch.any(site_positions >= lengths)):
            raise ValueError("Invalid protein length or site position")
        positions = torch.arange(proteins.shape[1], device=proteins.device)[None, :]
        site_marker = self.site_marker((positions == site_positions[:, None]).long())
        return self.context_projection(proteins.float()) + site_marker

    def global_padding_mask(self, proteins: torch.Tensor, lengths: torch.Tensor,
                            site_positions: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(proteins.shape[1], device=proteins.device)
        return positions[None, :] >= lengths[:, None]
