"""Matched component controls for the selected convolution-free site-input model."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_plm_global import PLMGlobalMultiscalePositionalBranch
from pcbert_kla_clean.positional_plm_site_ablations import (
    NoMultiscaleConvolutions, _local_summary,
)


class NoDirectSiteInput(NoMultiscaleConvolutions):
    """Keep full-protein attention while omitting the direct ESM2 site skip."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        return PLMGlobalMultiscalePositionalBranch.forward(
            self, local_tokens, proteins, lengths, site_positions,
        )


class NoGlobalAttentionSelected(NoMultiscaleConvolutions):
    """Keep the direct ESM2 site state, but omit full-protein attention."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.global_query = None
        self.global_attention = None
        self.site_marker = None
        self.classifier = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        if (torch.any(site_positions < 0) or torch.any(site_positions >= lengths) or
                proteins.ndim != 3 or proteins.shape[-1] != self.embedding_dim):
            raise ValueError("Invalid protein site embedding")
        center, local_context = _local_summary(self, local_tokens)
        batch = torch.arange(len(proteins), device=proteins.device)
        site_context = self.context_projection(proteins[batch, site_positions].float())
        return self.classifier(torch.cat((center, local_context, site_context), dim=-1)).squeeze(-1)


class MeanLocalPooling(NoMultiscaleConvolutions):
    """Replace lysine-guided local attention with mean pooling of BiLSTM states."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.attention = None

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        states, _ = self.encoder(self.encode_local(local_tokens))
        center = states[:, 25, :]
        local_context = states.mean(dim=1)
        global_tokens = self.encode_context(proteins, lengths, site_positions, center)
        global_context, _ = self.global_attention(
            self.make_global_query(center, local_context)[:, None, :],
            global_tokens, global_tokens,
            key_padding_mask=self.global_padding_mask(proteins, lengths, site_positions),
            need_weights=False,
        )
        batch = torch.arange(len(proteins), device=proteins.device)
        site_context = self.context_projection(proteins[batch, site_positions].float())
        return self.classifier(torch.cat((center, local_context,
                                          global_context[:, 0], site_context), dim=-1)).squeeze(-1)


class NoLocalPositionEmbeddings(NoMultiscaleConvolutions):
    """Use residue embeddings alone as the local BiLSTM input."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.position = None

    def encode_local(self, local_tokens: torch.Tensor) -> torch.Tensor:
        return self.residue(local_tokens)


class OneLayerBiLSTM(NoMultiscaleConvolutions):
    """Use one bidirectional recurrent layer instead of two."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.encoder = nn.LSTM(64, 64, num_layers=1, batch_first=True, bidirectional=True)


FACTORIES = {
    "no_direct_site_input": NoDirectSiteInput,
    "no_global_attention": NoGlobalAttentionSelected,
    "mean_local_pooling": MeanLocalPooling,
    "no_local_position_embeddings": NoLocalPositionEmbeddings,
    "one_layer_bilstm": OneLayerBiLSTM,
}
