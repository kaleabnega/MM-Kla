"""Matched component controls for the masked-mean ESM2 context candidate."""

from __future__ import annotations

import torch
from torch import nn

from pcbert_kla_clean.positional_selected_followup_ablations import MeanProteinContext
from pcbert_kla_clean.positional_plm_site_ablations import _local_summary


def protein_mean(model: MeanProteinContext, proteins: torch.Tensor,
                 lengths: torch.Tensor, site_positions: torch.Tensor,
                 center: torch.Tensor) -> torch.Tensor:
    tokens = model.encode_context(proteins, lengths, site_positions, center)
    valid = ~model.global_padding_mask(proteins, lengths, site_positions)
    return (tokens * valid[:, :, None]).sum(dim=1) / lengths[:, None]


def direct_site(model: MeanProteinContext, proteins: torch.Tensor,
                site_positions: torch.Tensor) -> torch.Tensor:
    batch = torch.arange(len(proteins), device=proteins.device)
    return model.context_projection(proteins[batch, site_positions].float())


class ESM2Only(MeanProteinContext):
    """Use only candidate-site and full-protein ESM2 representations."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.residue = None
        self.position = None
        self.encoder = None
        self.attention = None
        self.classifier = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        global_context = protein_mean(self, proteins, lengths, site_positions,
                                      torch.empty(0, device=proteins.device))
        site_context = direct_site(self, proteins, site_positions)
        return self.classifier(torch.cat((global_context, site_context), dim=-1)).squeeze(-1)


class NoDirectLocalCenter(MeanProteinContext):
    """Keep the local center as attention query but omit its classifier skip."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        center, local_context = _local_summary(self, local_tokens)
        global_context = protein_mean(self, proteins, lengths, site_positions, center)
        site_context = direct_site(self, proteins, site_positions)
        return self.classifier(torch.cat((local_context, global_context,
                                          site_context), dim=-1)).squeeze(-1)


class OneLayerLocalBiLSTM(MeanProteinContext):
    """Replace the two-layer local BiLSTM with one layer."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.encoder = nn.LSTM(64, 64, num_layers=1, batch_first=True, bidirectional=True)


class NoDirectESM2Site(MeanProteinContext):
    """Use full-protein ESM2 context without a separate ESM2 site skip."""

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


class MeanLocalContext(MeanProteinContext):
    """Replace local site-conditioned attention with mean BiLSTM pooling."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.attention = None

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        states, _ = self.encoder(self.encode_local(local_tokens))
        center, local_context = states[:, 25, :], states.mean(dim=1)
        global_context = protein_mean(self, proteins, lengths, site_positions, center)
        site_context = direct_site(self, proteins, site_positions)
        return self.classifier(torch.cat((center, local_context,
                                          global_context, site_context), dim=-1)).squeeze(-1)


class NoProteinSiteMarker(MeanProteinContext):
    """Do not mark the candidate site in the full-protein ESM2 token bank."""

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


class JointlySimplified(NoProteinSiteMarker):
    """Remove ESM2 site skip, local attention, and protein-site marker together."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.attention = None
        self.classifier = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, local_tokens: torch.Tensor, proteins: torch.Tensor,
                lengths: torch.Tensor, site_positions: torch.Tensor) -> torch.Tensor:
        states, _ = self.encoder(self.encode_local(local_tokens))
        center, local_context = states[:, 25, :], states.mean(dim=1)
        global_context = protein_mean(self, proteins, lengths, site_positions, center)
        return self.classifier(torch.cat((center, local_context,
                                          global_context), dim=-1)).squeeze(-1)


class NoLocalPositionEmbeddings(MeanProteinContext):
    """Remove explicit learned positions from the local BiLSTM input."""

    def __init__(self, embedding_dim: int = 640) -> None:
        super().__init__(embedding_dim)
        self.position = None

    def encode_local(self, local_tokens: torch.Tensor) -> torch.Tensor:
        return self.residue(local_tokens)


FACTORIES = {
    "esm2_only": ESM2Only,
    "no_direct_local_center": NoDirectLocalCenter,
    "one_layer_local_bilstm": OneLayerLocalBiLSTM,
    "no_direct_esm2_site": NoDirectESM2Site,
    "mean_local_context": MeanLocalContext,
    "no_protein_site_marker": NoProteinSiteMarker,
    "jointly_simplified": JointlySimplified,
    "no_local_position_embeddings": NoLocalPositionEmbeddings,
}
