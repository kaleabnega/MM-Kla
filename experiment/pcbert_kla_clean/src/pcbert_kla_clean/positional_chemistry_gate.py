"""Site-relative biochemical modulation of the multiscale positional encoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)
from pcbert_kla_clean.positional_order_context_development import OrderContextPositionalBranch
from pcbert_kla_clean.stacked_development import AA


HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
CHARGE = {"D": -1.0, "E": -1.0, "H": 0.1, "K": 1.0, "R": 1.0}


class ChemistryGatedMultiscalePositionalBranch(
        MultiscaleLocalOrderContextPositionalBranch):
    """Modulate local motif responses using site-relative residue properties."""

    def __init__(self) -> None:
        super().__init__()
        properties = torch.tensor(
            [[HYDROPATHY[residue] / 4.5, CHARGE.get(residue, 0.0)]
             for residue in AA], dtype=torch.float32,
        )
        offsets = (torch.arange(51, dtype=torch.float32) - 25) / 25
        self.register_buffer("residue_properties", properties)
        self.register_buffer("relative_offsets", offsets)
        self.chemistry_gate = nn.Linear(6, 64, bias=False)
        nn.init.zeros_(self.chemistry_gate.weight)

    def encode_local(self, local_tokens: torch.Tensor) -> torch.Tensor:
        embedded = OrderContextPositionalBranch.encode_local(self, local_tokens)
        channels_first = embedded.transpose(1, 2)
        motifs = torch.cat([layer(channels_first) for layer in self.local_scales], dim=1)
        refinement = self.local_projection(F.gelu(motifs)).transpose(1, 2)

        properties = self.residue_properties[local_tokens]
        offset = self.relative_offsets[None, :, None].expand(len(local_tokens), -1, -1)
        gate_input = torch.cat(
            (properties, offset, offset.abs(), properties * offset), dim=-1,
        )
        scale = 1 + torch.tanh(self.chemistry_gate(gate_input))
        return self.local_norm(embedded + self.local_dropout(refinement * scale))
