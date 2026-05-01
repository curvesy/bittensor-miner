import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel


class PatchAwareBinaryHead(nn.Module):
    def __init__(self, hidden_size, num_classes=2, mode="mil_topk", topk_fraction=0.10, min_topk=8, l2_normalize_features=True):
        super().__init__()
        self.mode = str(mode)
        self.topk_fraction = float(topk_fraction)
        self.min_topk = int(min_topk)
        self.l2_normalize_features = bool(l2_normalize_features)
        if self.mode != "mil_topk":
            raise ValueError("this package template is locked to mil_topk")
        self.global_norm = nn.LayerNorm(hidden_size)
        self.global_classifier = nn.Linear(hidden_size, num_classes)
        self.patch_norm = nn.LayerNorm(hidden_size)
        self.patch_classifier = nn.Linear(hidden_size, num_classes)
        self.fusion_logit = nn.Parameter(torch.tensor(0.0))

    def compute_topk_count(self, num_patches):
        if num_patches <= 0:
            return 1
        requested = max(self.min_topk, int(math.ceil(self.topk_fraction * num_patches)))
        return min(num_patches, requested)

    def forward(self, cls_token, register_tokens, patch_tokens):
        if patch_tokens.shape[1] == 0:
            patch_tokens = cls_token.unsqueeze(1)
        if self.l2_normalize_features:
            cls_token = torch.nn.functional.normalize(cls_token, p=2, dim=-1)
            patch_tokens = torch.nn.functional.normalize(patch_tokens, p=2, dim=-1)
        global_logits = self.global_classifier(self.global_norm(cls_token))
        patch_logits = self.patch_classifier(self.patch_norm(patch_tokens))
        fake_scores = patch_logits[..., 1] - patch_logits[..., 0]
        k = self.compute_topk_count(patch_tokens.shape[1])
        topk_idx = torch.topk(fake_scores, k=k, dim=1).indices
        gathered = torch.gather(patch_logits, 1, topk_idx.unsqueeze(-1).expand(-1, -1, patch_logits.shape[-1]))
        local_logits = gathered.mean(dim=1)
        fusion_weight = torch.sigmoid(self.fusion_logit)
        return (1.0 - fusion_weight) * global_logits + fusion_weight * local_logits


class OfflineDinov3MilTopKLayerNorm(nn.Module):
    def __init__(
        self,
        package_dir,
        num_classes=2,
        image_size=288,
        image_mean=None,
        image_std=None,
        backbone_file="backbone.safetensors",
        trainable_file="trainable_params.safetensors",
        calibrator_temperature=1.0,
        calibrator_bias=None,
        calibrator_alpha=0.0,
        topk_fraction=0.10,
        min_topk=8,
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
        # F.1 logit-shift alpha: z' = z/T + bias - [alpha, -alpha]
        alpha = float(calibrator_alpha)
        self.register_buffer("calibrator_alpha_shift", torch.tensor([alpha, -alpha]).view(1, int(num_classes)))
        package_dir = Path(package_dir)
        config = AutoConfig.from_pretrained(str(package_dir), local_files_only=True)
        self.num_register_tokens = int(config.to_dict().get("num_register_tokens", 0) or 0)
        self.backbone = AutoModel.from_config(config)
        self.backbone.load_state_dict(load_file(str(package_dir / backbone_file)), strict=True)
        hidden = int(config.hidden_size)
        self.head = PatchAwareBinaryHead(
            hidden_size=hidden,
            num_classes=int(num_classes),
            mode="mil_topk",
            topk_fraction=topk_fraction,
            min_topk=min_topk,
            l2_normalize_features=True,
        )
        state = load_file(str(package_dir / trainable_file))
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError("unexpected trainable keys: " + ",".join(unexpected))
        self.backbone.train(False)
        self.head.train(False)

    def _split_tokens(self, last_hidden_state):
        cls_token = last_hidden_state[:, 0]
        available_after_cls = max(0, last_hidden_state.shape[1] - 1)
        num_register_tokens = min(self.num_register_tokens, available_after_cls)
        register_tokens = None
        if num_register_tokens > 0:
            register_tokens = last_hidden_state[:, 1 : 1 + num_register_tokens]
        patch_start = 1 + num_register_tokens
        patch_tokens = last_hidden_state[:, patch_start:]
        if patch_tokens.shape[1] == 0 and available_after_cls > 0:
            patch_tokens = last_hidden_state[:, 1:]
        return cls_token, register_tokens, patch_tokens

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
        cls_token, register_tokens, patch_tokens = self._split_tokens(outputs.last_hidden_state)
        logits = self.head(cls_token, register_tokens, patch_tokens)
        calibrated = logits.float() / self.calibrator_temperature.to(logits.device) + self.calibrator_bias.to(logits.device)
        return calibrated - self.calibrator_alpha_shift.to(logits.device)


def load_model(weights_path, num_classes=2, image_size=288, image_mean=None, image_std=None, backbone_file="backbone.safetensors", **kwargs):
    package_dir = Path(weights_path).parent
    model = OfflineDinov3MilTopKLayerNorm(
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
