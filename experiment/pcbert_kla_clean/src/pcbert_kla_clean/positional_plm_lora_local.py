"""Task-adapted ESM2 inputs for the single multiscale positional predictor."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from pcbert_kla_clean.positional_multiscale_local import (
    MultiscaleLocalOrderContextPositionalBranch,
)


MODEL_REVISION = "a695f6045e2e32885fa60af20c13cb35398ce30c"
MODEL_NAME = "facebook/esm2_t30_150M_UR50D"


def load_lora_backbone(snapshot: Path):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    if snapshot.name != MODEL_REVISION or not (snapshot / "model.safetensors").is_file():
        raise ValueError("Expected the pinned, locally cached ESM2-150M snapshot")
    backbone = AutoModel.from_pretrained(snapshot, local_files_only=True,
                                         use_safetensors=True)
    if backbone.config.hidden_size != 640 or backbone.config.num_hidden_layers != 30:
        raise ValueError("Unexpected ESM2 checkpoint dimensions")
    backbone = get_peft_model(backbone, LoraConfig(
        r=8, lora_alpha=16, target_modules=["query", "value"],
        lora_dropout=0.1, bias="none",
    ))
    if len(backbone.targeted_module_names) != 60:
        raise ValueError("Expected query and value adapters in all 30 ESM2 layers")
    return backbone


class TrainablePLMMultiscalePositionalBranch(
        MultiscaleLocalOrderContextPositionalBranch):
    """Replace local residue lookup with adapted ESM2; retain all downstream paths."""

    def __init__(self, backbone: nn.Module, hidden_size: int = 640) -> None:
        super().__init__()
        self.backbone = backbone
        self.residue = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 64))

    def encode_local(self, local_tokens: torch.Tensor) -> torch.Tensor:
        if local_tokens.ndim != 2 or local_tokens.shape[1] != 53:
            raise ValueError("Expected 51 residue tokens with ESM2 special tokens")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=local_tokens.is_cuda):
            encoded = self.backbone(input_ids=local_tokens).last_hidden_state[:, 1:-1]
        if encoded.shape[1:] != (51, self.residue[0].normalized_shape[0]):
            raise ValueError("ESM2 residue outputs are not aligned to the site window")
        return super().encode_local(encoded.float())


def make_optimizer(model: TrainablePLMMultiscalePositionalBranch):
    adapter = [parameter for parameter in model.backbone.parameters()
               if parameter.requires_grad]
    head = [parameter for name, parameter in model.named_parameters()
            if parameter.requires_grad and not name.startswith("backbone.")]
    if not adapter or not head:
        raise ValueError("Both LoRA adapters and positional predictor must be trainable")
    return torch.optim.AdamW([
        {"params": adapter, "lr": 1e-4},
        {"params": head, "lr": 1e-3},
    ], weight_decay=0.01)
