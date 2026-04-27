from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel


@dataclass(frozen=True)
class BackboneSpec:
    model_name: str
    image_mean: list[float]
    image_std: list[float]
    image_size: int
    hidden_size: int


def inspect_backbone(model_name: str, token: bool | str = True) -> BackboneSpec:
    processor = AutoImageProcessor.from_pretrained(model_name, token=token)
    backbone = AutoModel.from_pretrained(model_name, token=token)
    size = processor.size
    image_size = int(size["height"] if isinstance(size, dict) else size)
    return BackboneSpec(
        model_name=model_name,
        image_mean=list(processor.image_mean),
        image_std=list(processor.image_std),
        image_size=image_size,
        hidden_size=int(backbone.config.hidden_size),
    )


class Dinov3BinaryClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int = 2, dropout: float = 0.1, token: bool | str = True):
        super().__init__()
        self.model_name = model_name
        self.backbone = AutoModel.from_pretrained(model_name, token=token)
        hidden = int(self.backbone.config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=pixel_values)
        pooled = outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else outputs.last_hidden_state[:, 0]
        return self.head(pooled)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


def build_processor(model_name: str, token: bool | str = True) -> Any:
    return AutoImageProcessor.from_pretrained(model_name, token=token)
