"""Condition local motif encoding on the existing full-protein context."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_global_development import CHUNKS
from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)


class ProteinConditionedMultiscalePositionalBranch(
        MultiscaleLocalOrderContextPositionalBranch):
    """Use protein context before the local BiLSTM without adding a predictor."""

    def __init__(self) -> None:
        super().__init__()
        self.context_film = nn.Linear(128, 128)
        nn.init.zeros_(self.context_film.weight)
        nn.init.zeros_(self.context_film.bias)

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        global_tokens = self.encode_protein(proteins, lengths, site_positions)
        site_bin = torch.clamp(site_positions * CHUNKS // lengths, max=CHUNKS - 1)
        site_context = global_tokens[
            torch.arange(len(proteins), device=proteins.device), site_bin,
        ]
        conditioning = torch.cat((global_tokens.mean(dim=1), site_context), dim=-1)
        scale, shift = self.context_film(conditioning).chunk(2, dim=-1)

        embedded = self.encode_local(local_tokens)
        embedded = embedded * (1 + scale.tanh()[:, None, :]) + shift[:, None, :]
        states, _ = self.encoder(embedded)
        center = states[:, 25, :]
        query = center[:, None, :].expand_as(states)
        weights = torch.softmax(self.attention(torch.cat((states, query), dim=-1)), dim=1)
        local_context = (weights * states).sum(dim=1)
        global_context, _ = self.global_attention(
            self.make_global_query(center, local_context)[:, None, :],
            global_tokens, global_tokens,
            key_padding_mask=self.global_padding_mask(proteins, lengths, site_positions),
            need_weights=False,
        )
        return self.classifier(
            torch.cat((center, local_context, global_context[:, 0]), dim=-1)
        ).squeeze(-1)
