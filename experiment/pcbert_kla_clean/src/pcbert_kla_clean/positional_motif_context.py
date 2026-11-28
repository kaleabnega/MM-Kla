"""Motif-informed full-protein query for the multiscale positional predictor."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)


class MotifContextPositionalBranch(MultiscaleLocalOrderContextPositionalBranch):
    """Let pooled site-window motifs refine the full-protein attention query."""

    def __init__(self) -> None:
        super().__init__()
        self.local_query = nn.Linear(128, 64, bias=False)
        nn.init.zeros_(self.local_query.weight)

    def make_global_query(self, center: torch.Tensor,
                          local_context: torch.Tensor) -> torch.Tensor:
        return self.global_query(center) + self.local_query(local_context)
