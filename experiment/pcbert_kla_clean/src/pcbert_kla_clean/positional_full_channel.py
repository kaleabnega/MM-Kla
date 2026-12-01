"""Full-channel local motif filters for the single positional predictor."""

from __future__ import annotations

from torch import nn

from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)


class FullChannelMultiscalePositionalBranch(MultiscaleLocalOrderContextPositionalBranch):
    """Allow each local filter to mix residue-embedding channels."""

    def __init__(self) -> None:
        super().__init__()
        self.local_scales = nn.ModuleList(
            nn.Conv1d(64, 64, width, padding=width // 2)
            for width in (3, 5, 9)
        )
