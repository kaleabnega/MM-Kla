"""Component and jointly simplified controls for the ESM2 site-input predictor."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)
from pcbert_kla_clean.positional_plm_site_skip import PLMSiteSkipPositionalBranch
from pcbert_kla_clean.stacked_development import AA


def _local_summary(model: nn.Module, local_tokens: torch.Tensor):
    states, _ = model.encoder(model.encode_local(local_tokens))
    center = states[:, 25, :]
    query = center[:, None, :].expand_as(states)
    weights = torch.softmax(model.attention(torch.cat((states, query), dim=-1)), dim=1)
    return center, (weights * states).sum(dim=1)


class NoGlobalAttention(PLMSiteSkipPositionalBranch):
    """Keep the ESM2 lysine state but remove full-protein attention."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim=embedding_dim)
        self.global_query = None
        self.global_attention = None
        self.site_marker = None
        self.classifier = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        if torch.any(site_positions < 0) or torch.any(site_positions >= lengths):
            raise ValueError("Invalid candidate site position")
        center, local_context = _local_summary(self, local_tokens)
        batch = torch.arange(len(proteins), device=proteins.device)
        site_context = self.context_projection(proteins[batch, site_positions].float())
        return self.classifier(torch.cat((center, local_context, site_context), dim=-1)).squeeze(-1)


class NoESM2Context(MultiscaleLocalOrderContextPositionalBranch):
    """Retain only local convolutions, BiLSTM, and site-guided local attention."""

    def __init__(self) -> None:
        super().__init__()
        self.protein_residue = None
        self.protein_depthwise = None
        self.protein_pointwise = None
        self.global_position = None
        self.site_marker = None
        self.global_query = None
        self.global_attention = None
        self.classifier = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        center, local_context = _local_summary(self, local_tokens)
        return self.classifier(torch.cat((center, local_context), dim=-1)).squeeze(-1)


class NoMultiscaleConvolutions(PLMSiteSkipPositionalBranch):
    """Remove the 3-, 5-, and 9-residue motif filters; retain all other paths."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim=embedding_dim)
        self.local_scales = None
        self.local_projection = None
        self.local_norm = None
        self.local_dropout = None

    def encode_local(self, local_tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(51, device=local_tokens.device)
        return self.residue(local_tokens) + self.position(positions)[None, :, :]


class SelectedSiteInputPositionalBranch(NoMultiscaleConvolutions):
    """Validation-selected site-input model without multiscale convolutions."""


class LocalOnlyNoConvolutions(NoESM2Context):
    """Matched local-only control for the selected convolution-free model."""

    def __init__(self) -> None:
        super().__init__()
        self.local_scales = None
        self.local_projection = None
        self.local_norm = None
        self.local_dropout = None

    def encode_local(self, local_tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(51, device=local_tokens.device)
        return self.residue(local_tokens) + self.position(positions)[None, :, :]


class JointlySimplifiedSiteInput(nn.Module):
    """Mean-pooled local embeddings plus the ESM2 site state; no recurrent/attention/conv."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.residue = nn.Embedding(len(AA), 64)
        self.position = nn.Embedding(51, 64)
        self.context_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim), nn.Linear(embedding_dim, 64), nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        if (torch.any(site_positions < 0) or torch.any(site_positions >= lengths) or
                proteins.ndim != 3 or proteins.shape[-1] != self.embedding_dim):
            raise ValueError("Invalid protein site embedding")
        positions = torch.arange(51, device=local_tokens.device)
        local_context = (self.residue(local_tokens) + self.position(positions)[None, :, :]).mean(dim=1)
        batch = torch.arange(len(proteins), device=proteins.device)
        site_context = self.context_projection(proteins[batch, site_positions].float())
        return self.classifier(torch.cat((local_context, site_context), dim=-1)).squeeze(-1)
