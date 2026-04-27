from __future__ import annotations

import argparse
from pathlib import Path


SMOKE_MODEL_PY = '''import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class SmokeImageDetector(nn.Module):
    def __init__(self, num_classes=2, image_size=224):
        super().__init__()
        self.image_size = int(image_size)
        self.register_buffer("mean", torch.tensor([0.430, 0.411, 0.296]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.213, 0.156, 0.143]).view(1, 3, 1, 1))
        self.head = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = x.contiguous()
        if x.dtype != torch.uint8:
            x = x.to(torch.uint8)
        x = x.float() / 255.0
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        mean = x.mean(dim=(2, 3))
        std = x.std(dim=(2, 3), unbiased=False)
        features = torch.cat([mean, std], dim=1)
        return self.head(features)


def load_model(weights_path, num_classes=2, image_size=224, **kwargs):
    model = SmokeImageDetector(num_classes=num_classes, image_size=image_size)
    state_dict = load_file(weights_path)
    model.load_state_dict(state_dict)
    model.train(False)
    return model
'''


def write_smoke_model(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(SMOKE_MODEL_PY, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render package model.py.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_smoke_model(args.output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
