"""Full-protein-path controls with an unchanged local BiLSTM pathway."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_mean_context_ablations import (
    NoProteinSiteMarker, direct_site, protein_mean,
)
from pcbert_kla_clean.positional_plm_site_ablations import _local_summary
from pcbert_kla_clean.positional_selected_followup_ablations import MeanProteinContext


class DirectESM2SiteOnly(MeanProteinContext):
    """Remove protein-wide pooling but retain the contextual ESM2 site state."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.site_marker = None
        self.classifier = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        center, local_context = _local_summary(self, local_tokens)
        if (torch.any(lengths < 1) or torch.any(lengths > proteins.shape[1]) or
                torch.any(site_positions < 0) or torch.any(site_positions >= lengths) or
                proteins.ndim != 3 or proteins.shape[-1] != self.embedding_dim):
            raise ValueError("Invalid full-protein site embedding")
        site_context = direct_site(self, proteins, site_positions)
        return self.classifier(torch.cat((center, local_context,
                                          site_context), dim=-1)).squeeze(-1)


class MeanWithoutSiteOrMarker(NoProteinSiteMarker):
    """Retain protein-wide ESM2 pooling without target-specific ESM2 inputs."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        center, local_context = _local_summary(self, local_tokens)
        global_context = protein_mean(self, proteins, lengths, site_positions, center)
        return self.classifier(torch.cat((center, local_context,
                                          global_context), dim=-1)).squeeze(-1)


class SiteNeighborhoodESM2Mean(MeanProteinContext):
    """Pool only ESM2 tokens within 25 residues of the candidate site."""

    def neighborhood_mean(self, proteins: torch.Tensor, lengths: torch.Tensor,
                          site_positions: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        tokens = self.encode_context(proteins, lengths, site_positions, center)
        positions = torch.arange(proteins.shape[1], device=proteins.device)[None, :]
        valid = ((positions < lengths[:, None]) &
                 ((positions - site_positions[:, None]).abs() <= 25))
        counts = valid.sum(dim=1)
        if torch.any(counts < 1):
            raise ValueError("Site neighborhood has no valid protein residues")
        return (tokens * valid[:, :, None]).sum(dim=1) / counts[:, None]

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        center, local_context = _local_summary(self, local_tokens)
        global_context = self.neighborhood_mean(proteins, lengths, site_positions, center)
        site_context = direct_site(self, proteins, site_positions)
        return self.classifier(torch.cat((center, local_context, global_context,
                                          site_context), dim=-1)).squeeze(-1)


FACTORIES = {
    "direct_esm2_site_only": DirectESM2SiteOnly,
    "mean_without_site_or_marker": MeanWithoutSiteOrMarker,
    "site_neighborhood_esm2_mean": SiteNeighborhoodESM2Mean,
}
