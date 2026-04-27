import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel


class OfflineDinov3FrozenProbe(nn.Module):
    def __init__(self, package_dir, num_classes=2, image_size=224, image_mean=None, image_std=None, backbone_file="backbone.safetensors", head_file="head.safetensors"):
        super().__init__()
        self.image_size = int(image_size)
        mean = image_mean if image_mean is not None else [0.485, 0.456, 0.406]
        std = image_std if image_std is not None else [0.229, 0.224, 0.225]
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        package_dir = Path(package_dir)
        config = AutoConfig.from_pretrained(str(package_dir), local_files_only=True)
        self.backbone = AutoModel.from_config(config)
        backbone_state = load_file(str(package_dir / backbone_file))
        self.backbone.load_state_dict(backbone_state, strict=True)
        hidden = int(config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(0.0),
            nn.Linear(hidden, int(num_classes)),
        )
        head_state = load_file(str(package_dir / head_file))
        self.head.load_state_dict(head_state, strict=True)
        self.backbone.train(False)
        self.head.train(False)

    def forward(self, x):
        x = x.contiguous()
        if x.dtype != torch.uint8:
            x = x.to(torch.uint8)
        x = x.float() / 255.0
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        outputs = self.backbone(pixel_values=x)
        pooled = outputs.pooler_output
        return self.head(pooled)


def load_model(weights_path, num_classes=2, image_size=224, image_mean=None, image_std=None, backbone_file="backbone.safetensors", **kwargs):
    package_dir = Path(weights_path).parent
    model = OfflineDinov3FrozenProbe(
        package_dir=package_dir,
        num_classes=num_classes,
        image_size=image_size,
        image_mean=image_mean,
        image_std=image_std,
        backbone_file=backbone_file,
        head_file=Path(weights_path).name,
    )
    model.train(False)
    return model
