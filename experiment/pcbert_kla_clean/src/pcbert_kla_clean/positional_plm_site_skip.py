"""Direct candidate-site ESM2 context for the single positional predictor."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_plm_global import PLMGlobalMultiscalePositionalBranch


class PLMSiteSkipPositionalBranch(PLMGlobalMultiscalePositionalBranch):
    """Expose the candidate lysine's contextual PLM state to the classifier."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim=embedding_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        embedded = self.encode_local(local_tokens)
        states, _ = self.encoder(embedded)
        center = states[:, 25, :]
        query = center[:, None, :].expand_as(states)
        weights = torch.softmax(self.attention(torch.cat((states, query), dim=-1)), dim=1)
        local_context = (weights * states).sum(dim=1)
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
