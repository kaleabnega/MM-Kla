"""Multiscale positional predictor with a relative-position local Transformer."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)


WINDOW = 51
HEADS = 4


class RelativeTransformerBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(128)
        self.attention = nn.MultiheadAttention(128, HEADS, dropout=0.2, batch_first=True)
        self.relative_bias = nn.Parameter(torch.zeros(HEADS, 2 * WINDOW - 1))
        positions = torch.arange(WINDOW)
        self.register_buffer(
            "relative_index", positions[:, None] - positions[None, :] + WINDOW - 1,
            persistent=False,
        )
        self.feedforward_norm = nn.LayerNorm(128)
        self.feedforward = nn.Sequential(
            nn.Linear(128, 256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.Dropout(0.2),
        )
        self.dropout = nn.Dropout(0.2)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        batch_size, length, width = states.shape
        if length != WINDOW or width != 128:
            raise ValueError(f"Expected [batch, {WINDOW}, 128] local states")
        normalized = self.attention_norm(states)
        bias = self.relative_bias[:, self.relative_index].repeat(batch_size, 1, 1)
        attended, _ = self.attention(normalized, normalized, normalized,
                                     attn_mask=bias, need_weights=False)
        states = states + self.dropout(attended)
        return states + self.feedforward(self.feedforward_norm(states))


class RelativeTransformerEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(64, 128)
        self.blocks = nn.ModuleList(RelativeTransformerBlock() for _ in range(2))
        self.norm = nn.LayerNorm(128)

    def forward(self, embedded: torch.Tensor) -> tuple[torch.Tensor, None]:
        if embedded.ndim != 3 or embedded.shape[1:] != (WINDOW, 64):
            raise ValueError(f"Expected [batch, {WINDOW}, 64] local embeddings")
        states = self.projection(embedded)
        for block in self.blocks:
            states = block(states)
        return self.norm(states), None


class RelativeTransformerMultiscalePositionalBranch(
        MultiscaleLocalOrderContextPositionalBranch):
    """Replace only the local BiLSTM; retain local filters and protein context."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = RelativeTransformerEncoder()
