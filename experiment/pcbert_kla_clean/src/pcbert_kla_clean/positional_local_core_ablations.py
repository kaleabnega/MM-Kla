"""Local-path controls for the masked-mean full-protein context model."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from pcbert_kla_clean.positional_mean_context_ablations import direct_site, protein_mean
from pcbert_kla_clean.positional_selected_followup_ablations import MeanProteinContext


class TokenwiseEncoder(nn.Module):
    """Match BiLSTM output width without sharing information across positions."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(64, 128)

    def forward(self, embedded: torch.Tensor):
        return torch.tanh(self.projection(embedded)), None


class NoLocalBiLSTM(MeanProteinContext):
    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.encoder = TokenwiseEncoder()


class MaskedLocalFlanks(MeanProteinContext):
    """Reserve a learned mask token for all noncentral local residues."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.residue = nn.Embedding(21, 64)


class ShuffledLocalFlanks(MeanProteinContext):
    """The runner shuffles flanks once per site, leaving the protein bank intact."""


class NoLocalRefinements(MeanProteinContext):
    """Keep BiLSTM and local residue identities, remove attention/center/positions."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.attention = None
        self.position = None
        self.classifier = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def encode_local(self, local_tokens: torch.Tensor) -> torch.Tensor:
        return self.residue(local_tokens)

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        states, _ = self.encoder(self.encode_local(local_tokens))
        global_context = protein_mean(self, proteins, lengths, site_positions, states[:, 25])
        site_context = direct_site(self, proteins, site_positions)
        return self.classifier(torch.cat((states.mean(dim=1), global_context,
                                          site_context), dim=-1)).squeeze(-1)


class LocalCompositionOnly(NoLocalRefinements):
    """Use order-free local residue composition alongside unchanged ESM2 context."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.encoder = TokenwiseEncoder()


def transform_local_tokens(tokens: torch.Tensor, variant: str) -> torch.Tensor:
    if variant not in {"masked_local_flanks", "shuffled_local_flanks"}:
        return tokens
    if tokens.ndim != 2 or tokens.shape[1] != 51 or torch.any(tokens < 0) or torch.any(tokens > 19):
        raise ValueError("Expected canonical 51-residue local tokens")
    transformed = tokens.clone()
    flanks = np.r_[0:25, 26:51]
    if variant == "masked_local_flanks":
        transformed[:, flanks] = 20
    else:
        rng = np.random.default_rng(8418)
        for row in range(len(tokens)):
            transformed[row, flanks] = tokens[row, flanks[rng.permutation(len(flanks))]]
    return transformed


FACTORIES = {
    "no_local_bilstm": NoLocalBiLSTM,
    "masked_local_flanks": MaskedLocalFlanks,
    "shuffled_local_flanks": ShuffledLocalFlanks,
    "no_local_refinements": NoLocalRefinements,
    "local_composition_only": LocalCompositionOnly,
}
