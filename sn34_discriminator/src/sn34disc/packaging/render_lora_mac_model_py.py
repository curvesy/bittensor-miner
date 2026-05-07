"""model.py template for F.2 LoRA-merged DINOv3-L MAC packages.

The package never imports peft. Backbone weights are the merged base model
(LoRA already baked in) loaded into a plain transformers.AutoModel.
"""
from __future__ import annotations

LORA_MAC_MODEL_PY = r'''from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel


class MACHead(nn.Module):
    """ShallowReal MAC head: CLS + each REG token + mean(patches) -> Linear(512) -> GELU -> Linear(2)."""

    def __init__(self, hidden_size, n_registers=0, dropout=0.0):
        super().__init__()
        self.n_registers = int(n_registers)
        n_parts = 1 + self.n_registers + 1
        self.mlp = nn.Sequential(
            nn.Linear(n_parts * hidden_size, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 2),
        )

    def forward(self, last_hidden_state):
        cls = last_hidden_state[:, 0]
        patches = last_hidden_state[:, 1 + self.n_registers :]
        parts = [cls]
        for i in range(self.n_registers):
            parts.append(last_hidden_state[:, 1 + i])
        parts.append(patches.mean(1))
        feat = torch.cat(parts, dim=-1).float()
        return self.mlp(feat)


class OfflineDinov3LoraMac(nn.Module):
    def __init__(
        self,
        package_dir,
        num_classes=2,
        image_size=384,
        image_mean=None,
        image_std=None,
        backbone_file="backbone.safetensors",
        trainable_file="trainable_params.safetensors",
        calibrator_temperature=1.0,
        calibrator_bias=None,
        calibrator_alpha=0.0,
        **kwargs,
    ):
        super().__init__()
        self.image_size = int(image_size)
        mean = image_mean if image_mean is not None else [0.485, 0.456, 0.406]
        std = image_std if image_std is not None else [0.229, 0.224, 0.225]
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.register_buffer("calibrator_temperature", torch.tensor(float(calibrator_temperature)))
        bias = calibrator_bias if calibrator_bias is not None else [0.0, 0.0]
        self.register_buffer("calibrator_bias", torch.tensor(bias).view(1, int(num_classes)))
        alpha = float(calibrator_alpha)
        self.register_buffer("calibrator_alpha_shift", torch.tensor([alpha, -alpha]).view(1, int(num_classes)))

        package_dir = Path(package_dir)
        config = AutoConfig.from_pretrained(str(package_dir), local_files_only=True)
        self.num_register_tokens = int(config.to_dict().get("num_register_tokens", 0) or 0)
        self.backbone = AutoModel.from_config(config)
        self.backbone.load_state_dict(load_file(str(package_dir / backbone_file)), strict=True)
        hidden = int(config.hidden_size)
        self.head = MACHead(hidden_size=hidden, n_registers=self.num_register_tokens, dropout=0.0)
        state = load_file(str(package_dir / trainable_file))
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError("unexpected trainable keys: " + ",".join(unexpected))
        self.backbone.train(False)
        self.head.train(False)

    def forward(self, x):
        if x.dtype != torch.uint8:
            raise TypeError("expected uint8 NCHW image tensor")
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("expected input shape [B, 3, H, W]")
        x = x.contiguous().float() / 255.0
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(
                x,
                size=(self.image_size, self.image_size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        outputs = self.backbone(pixel_values=x)
        logits = self.head(outputs.last_hidden_state)
        calibrated = logits.float() / self.calibrator_temperature.to(logits.device) + self.calibrator_bias.to(logits.device)
        return calibrated - self.calibrator_alpha_shift.to(logits.device)


def load_model(
    weights_path,
    num_classes=2,
    image_size=384,
    image_mean=None,
    image_std=None,
    backbone_file="backbone.safetensors",
    **kwargs,
):
    package_dir = Path(weights_path).parent
    model = OfflineDinov3LoraMac(
        package_dir=package_dir,
        num_classes=num_classes,
        image_size=image_size,
        image_mean=image_mean,
        image_std=image_std,
        backbone_file=backbone_file,
        trainable_file=Path(weights_path).name,
        **kwargs,
    )
    model.train(False)
    return model
'''
