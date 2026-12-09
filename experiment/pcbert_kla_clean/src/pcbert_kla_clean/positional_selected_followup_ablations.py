"""Additional controls for the selected convolution-free site-context model."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_plm_site_ablations import NoMultiscaleConvolutions
from pcbert_kla_clean.positional_selected_ablations import (
    NoDirectSiteInput, _local_summary,
)


class MeanProteinContext(NoMultiscaleConvolutions):
    """Use masked mean ESM2 context instead of query-based global attention."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.global_query = None
        self.global_attention = None

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        center, local_context = _local_summary(self, local_tokens)
        tokens = self.encode_context(proteins, lengths, site_positions, center)
        valid = ~self.global_padding_mask(proteins, lengths, site_positions)
        global_context = (tokens * valid[:, :, None]).sum(dim=1) / lengths[:, None]
        batch = torch.arange(len(proteins), device=proteins.device)
        site_context = self.context_projection(proteins[batch, site_positions].float())
        return self.classifier(torch.cat((center, local_context,
                                          global_context, site_context), dim=-1)).squeeze(-1)


class NoProteinSiteMarker(NoMultiscaleConvolutions):
    """Retain global attention without marking the candidate in the ESM2 token bank."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.site_marker = None

    def encode_context(self, proteins: torch.Tensor, lengths: torch.Tensor,
                       site_positions: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        if proteins.ndim != 3 or proteins.shape[-1] != self.embedding_dim:
            raise ValueError("Expected full-protein residue embeddings")
        if (torch.any(lengths < 1) or torch.any(lengths > proteins.shape[1]) or
                torch.any(site_positions < 0) or torch.any(site_positions >= lengths)):
            raise ValueError("Invalid protein length or site position")
        return self.context_projection(proteins.float())


class NoDirectLocalSiteState(NoMultiscaleConvolutions):
    """Keep the local site as attention query but omit its direct classifier input."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        center, local_context = _local_summary(self, local_tokens)
        tokens = self.encode_context(proteins, lengths, site_positions, center)
        global_context, _ = self.global_attention(
            self.make_global_query(center, local_context)[:, None, :],
            tokens, tokens,
            key_padding_mask=self.global_padding_mask(proteins, lengths, site_positions),
            need_weights=False,
        )
        batch = torch.arange(len(proteins), device=proteins.device)
        site_context = self.context_projection(proteins[batch, site_positions].float())
        return self.classifier(torch.cat((local_context, global_context[:, 0],
                                          site_context), dim=-1)).squeeze(-1)


class NoDirectSiteMeanLocal(NoDirectSiteInput):
    """Jointly omit the direct ESM2 site input and use mean local pooling."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.attention = None

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        states, _ = self.encoder(self.encode_local(local_tokens))
        center = states[:, 25, :]
        local_context = states.mean(dim=1)
        tokens = self.encode_context(proteins, lengths, site_positions, center)
        global_context, _ = self.global_attention(
            self.make_global_query(center, local_context)[:, None, :],
            tokens, tokens,
            key_padding_mask=self.global_padding_mask(proteins, lengths, site_positions),
            need_weights=False,
        )
        return self.classifier(torch.cat((center, local_context,
                                          global_context[:, 0]), dim=-1)).squeeze(-1)


FACTORIES = {
    "mean_protein_context": MeanProteinContext,
    "no_protein_site_marker": NoProteinSiteMarker,
    "no_direct_local_site_state": NoDirectLocalSiteState,
    "no_direct_site_mean_local": NoDirectSiteMeanLocal,
}
