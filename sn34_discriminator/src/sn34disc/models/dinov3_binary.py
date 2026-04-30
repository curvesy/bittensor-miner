from __future__ import annotations

import math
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


HEAD_MODES = ("cls", "mean_patch", "mac", "attn_pool", "mil_topk")
TUNING_MODES = ("frozen", "layernorm", "frozen_with_metric_head")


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


class PatchAwareBinaryHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_classes: int = 2,
        dropout: float = 0.1,
        mode: str = "mac",
        topk_fraction: float = 0.10,
        min_topk: int = 8,
        l2_normalize_features: bool = False,
    ):
        super().__init__()
        if mode not in {"mean_patch", "mac", "attn_pool", "mil_topk"}:
            raise ValueError(f"unsupported patch-aware head mode: {mode}")
        self.mode = mode
        self.topk_fraction = float(topk_fraction)
        self.min_topk = int(min_topk)
        self.l2_normalize_features = bool(l2_normalize_features)

        if mode == "mean_patch":
            self.norm = nn.LayerNorm(hidden_size)
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden_size, num_classes)
        elif mode == "mac":
            self.norm = nn.LayerNorm(hidden_size * 3)
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden_size * 3, num_classes)
        elif mode == "attn_pool":
            self.attn_score = nn.Linear(hidden_size, 1)
            self.norm = nn.LayerNorm(hidden_size * 2)
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden_size * 2, num_classes)
        else:
            self.global_norm = nn.LayerNorm(hidden_size)
            self.global_classifier = nn.Linear(hidden_size, num_classes)
            self.patch_norm = nn.LayerNorm(hidden_size)
            self.patch_classifier = nn.Linear(hidden_size, num_classes)
            self.fusion_logit = nn.Parameter(torch.tensor(0.0))

    def compute_topk_count(self, num_patches: int) -> int:
        if num_patches <= 0:
            return 1
        requested = max(self.min_topk, int(math.ceil(self.topk_fraction * num_patches)))
        return min(num_patches, requested)

    def _register_mean(self, cls_token: torch.Tensor, register_tokens: torch.Tensor | None) -> torch.Tensor:
        if register_tokens is None or register_tokens.shape[1] == 0:
            return torch.zeros_like(cls_token)
        return register_tokens.mean(dim=1)

    def forward(
        self,
        cls_token: torch.Tensor,
        register_tokens: torch.Tensor | None,
        patch_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if patch_tokens.shape[1] == 0:
            patch_tokens = cls_token.unsqueeze(1)
        if self.l2_normalize_features:
            cls_token = torch.nn.functional.normalize(cls_token, p=2, dim=-1)
            patch_tokens = torch.nn.functional.normalize(patch_tokens, p=2, dim=-1)
            if register_tokens is not None:
                register_tokens = torch.nn.functional.normalize(register_tokens, p=2, dim=-1)

        patch_mean = patch_tokens.mean(dim=1)
        if self.mode == "mean_patch":
            features = patch_mean
            return self.classifier(self.dropout(self.norm(features)))

        if self.mode == "mac":
            features = torch.cat([cls_token, self._register_mean(cls_token, register_tokens), patch_mean], dim=-1)
            return self.classifier(self.dropout(self.norm(features)))

        if self.mode == "attn_pool":
            weights = torch.softmax(self.attn_score(patch_tokens).squeeze(-1), dim=1).unsqueeze(-1)
            attn_pooled = (patch_tokens * weights).sum(dim=1)
            features = torch.cat([cls_token, attn_pooled], dim=-1)
            return self.classifier(self.dropout(self.norm(features)))

        global_logits = self.global_classifier(self.global_norm(cls_token))
        patch_logits = self.patch_classifier(self.patch_norm(patch_tokens))
        fake_scores = patch_logits[..., 1] - patch_logits[..., 0]
        k = self.compute_topk_count(patch_tokens.shape[1])
        topk_idx = torch.topk(fake_scores, k=k, dim=1).indices
        gathered = torch.gather(patch_logits, 1, topk_idx.unsqueeze(-1).expand(-1, -1, patch_logits.shape[-1]))
        local_logits = gathered.mean(dim=1)
        fusion_weight = torch.sigmoid(self.fusion_logit)
        return (1.0 - fusion_weight) * global_logits + fusion_weight * local_logits


class Dinov3BinaryClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_classes: int = 2,
        dropout: float = 0.1,
        token: bool | str = True,
        head_mode: str = "cls",
        topk_fraction: float = 0.10,
        min_topk: int = 8,
        l2_normalize_features: bool = False,
    ):
        super().__init__()
        if head_mode not in HEAD_MODES:
            raise ValueError(f"head_mode must be one of {HEAD_MODES}, got {head_mode!r}")
        self.model_name = model_name
        self.head_mode = head_mode
        self.l2_normalize_features = bool(l2_normalize_features)
        self.backbone = AutoModel.from_pretrained(model_name, token=token)
        hidden = int(self.backbone.config.hidden_size)
        if head_mode == "cls":
            self.head = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        else:
            self.head = PatchAwareBinaryHead(
                hidden_size=hidden,
                num_classes=num_classes,
                dropout=dropout,
                mode=head_mode,
                topk_fraction=topk_fraction,
                min_topk=min_topk,
                l2_normalize_features=l2_normalize_features,
            )

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True

    def configure_tuning_mode(self, tuning_mode: str) -> dict[str, int | float | str]:
        if tuning_mode not in TUNING_MODES:
            raise ValueError(f"tuning_mode must be one of {TUNING_MODES}, got {tuning_mode!r}")
        if tuning_mode in {"frozen", "frozen_with_metric_head"}:
            self.freeze_backbone()
        elif tuning_mode == "layernorm":
            for param in self.backbone.parameters():
                param.requires_grad = False
            for module in self.backbone.modules():
                if isinstance(module, nn.LayerNorm):
                    for param in module.parameters(recurse=False):
                        param.requires_grad = True
            # LayerNorm has no train/eval state, but keep the backbone in train mode
            # so future drop-path or aux-head ablations do not silently stay disabled.
            self.backbone.train()
        for param in self.head.parameters():
            param.requires_grad = True
        return self.trainable_parameter_report(tuning_mode)

    def trainable_parameter_report(self, tuning_mode: str = "") -> dict[str, int | float | str]:
        total = sum(param.numel() for param in self.parameters())
        trainable = sum(param.numel() for param in self.parameters() if param.requires_grad)
        backbone_trainable = sum(param.numel() for param in self.backbone.parameters() if param.requires_grad)
        head_trainable = sum(param.numel() for param in self.head.parameters() if param.requires_grad)
        return {
            "tuning_mode": tuning_mode,
            "total_parameters": int(total),
            "trainable_parameters": int(trainable),
            "backbone_trainable_parameters": int(backbone_trainable),
            "head_trainable_parameters": int(head_trainable),
            "trainable_percent": float(100.0 * trainable / max(1, total)),
        }

    def _split_tokens(self, last_hidden_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        cls_token = last_hidden_state[:, 0]
        configured_registers = int(getattr(self.backbone.config, "num_register_tokens", 0) or 0)
        available_after_cls = max(0, last_hidden_state.shape[1] - 1)
        num_register_tokens = min(configured_registers, available_after_cls)
        register_tokens = (
            last_hidden_state[:, 1 : 1 + num_register_tokens]
            if num_register_tokens > 0
            else None
        )
        patch_start = 1 + num_register_tokens
        patch_tokens = last_hidden_state[:, patch_start:]
        if patch_tokens.shape[1] == 0 and available_after_cls > 0:
            patch_tokens = last_hidden_state[:, 1:]
        return cls_token, register_tokens, patch_tokens

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=pixel_values)
        if self.head_mode == "cls":
            pooled = outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else outputs.last_hidden_state[:, 0]
            if self.l2_normalize_features:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            return self.head(pooled)
        cls_token, register_tokens, patch_tokens = self._split_tokens(outputs.last_hidden_state)
        return self.head(cls_token, register_tokens, patch_tokens)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


def build_processor(model_name: str, token: bool | str = True) -> Any:
    return AutoImageProcessor.from_pretrained(model_name, token=token)
