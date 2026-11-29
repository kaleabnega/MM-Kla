"""Site-conditioned full-sequence context for the multiscale positional model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)


RELATIVE_BOUNDARIES = (-256, -128, -64, -32, -16, -8, -1, 0, 1, 8, 16, 32, 64, 128, 256)


def relative_distance_bins(length: int, site_positions: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(length, device=site_positions.device)[None, :]
    distances = positions - site_positions[:, None]
    boundaries = torch.tensor(RELATIVE_BOUNDARIES, device=site_positions.device)
    return torch.bucketize(distances.contiguous(), boundaries, right=True)


class FullSequenceAttentionPositionalBranch(MultiscaleLocalOrderContextPositionalBranch):
    """Replace eight pooled protein tokens with target-conditioned residue attention."""

    def __init__(self) -> None:
        super().__init__()
        del self.global_position
        del self.site_marker
        self.relative_position = nn.Embedding(len(RELATIVE_BOUNDARIES) + 1, 64)

    def global_padding_mask(self, proteins: torch.Tensor, lengths: torch.Tensor,
                            site_positions: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(proteins.shape[1], device=proteins.device)[None, :]
        return positions >= lengths[:, None]

    def encode_context(self, proteins: torch.Tensor, lengths: torch.Tensor,
                       site_positions: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        if (proteins.ndim != 2 or lengths.shape != (len(proteins),) or
                site_positions.shape != (len(proteins),) or
                torch.any(lengths < 1) or torch.any(lengths > proteins.shape[1]) or
                torch.any(site_positions < 0) or torch.any(site_positions >= lengths)):
            raise ValueError("Invalid protein lengths or site positions")
        embedded = self.protein_residue(proteins).transpose(1, 2)
        states = F.gelu(self.protein_pointwise(self.protein_depthwise(embedded))).transpose(1, 2)
        relative = relative_distance_bins(proteins.shape[1], site_positions)
        return states + self.relative_position(relative)
