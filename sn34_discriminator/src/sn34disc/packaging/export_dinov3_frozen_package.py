from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from textwrap import dedent

import yaml
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoImageProcessor

from sn34disc.calibration.fold import fold_calibrator_files
from sn34disc.packaging.common import sha256_file, write_json


MODEL_TEMPLATE = '''\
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
'''


def _copy_snapshot_file(snapshot_dir: Path, name: str, destination: Path) -> Path:
    source = snapshot_dir / name
    if not source.exists():
        raise FileNotFoundError(f"missing snapshot file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def _inspect_snapshot(snapshot_dir: Path) -> dict[str, object]:
    processor = AutoImageProcessor.from_pretrained(str(snapshot_dir), local_files_only=True)
    config = AutoConfig.from_pretrained(str(snapshot_dir), local_files_only=True)
    size = processor.size
    image_size = int(size["height"] if isinstance(size, dict) else size)
    return {
        "image_mean": list(processor.image_mean),
        "image_std": list(processor.image_std),
        "image_size": image_size,
        "hidden_size": int(config.hidden_size),
    }


def export_package(
    model_name: str,
    head_safetensors: Path,
    output_dir: Path,
    revision: str | None = None,
    token: bool | str = True,
    local_files_only: bool = True,
    calibrator_safetensors: Path | None = None,
    calibrator_convention: str = "post_scale_bias",
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = Path(
        snapshot_download(
            repo_id=model_name,
            revision=revision,
            token=token,
            allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
            local_files_only=local_files_only,
        )
    )
    spec = _inspect_snapshot(snapshot)
    config_path = _copy_snapshot_file(snapshot, "config.json", output_dir / "config.json")
    preprocessor_path = _copy_snapshot_file(snapshot, "preprocessor_config.json", output_dir / "preprocessor_config.json")
    backbone_path = _copy_snapshot_file(snapshot, "model.safetensors", output_dir / "backbone.safetensors")
    head_path = output_dir / "head.safetensors"
    calibrator_fold_report = None
    if calibrator_safetensors is None:
        shutil.copy2(head_safetensors, head_path)
        calibrator_mode = "none"
    else:
        fold_result = fold_calibrator_files(
            head_safetensors,
            calibrator_safetensors,
            head_path,
            convention=calibrator_convention,
        )
        calibrator_mode = "folded_head"
        calibrator_fold_report = {
            "temperature": fold_result.temperature,
            "bias": fold_result.bias,
            "convention": fold_result.convention,
            "folded_weight_key": fold_result.folded_weight_key,
            "folded_bias_key": fold_result.folded_bias_key,
            "max_abs_diff": fold_result.max_abs_diff,
            "calibrator_safetensors": str(calibrator_safetensors),
        }
    model_py = output_dir / "model.py"
    model_py.write_text(MODEL_TEMPLATE, encoding="utf-8")
    config = {
        "name": output_dir.name,
        "version": "0.1.0",
        "modality": "image",
        "dtype": "bfloat16",
        "preprocessing": {
            "resize": [spec["image_size"], spec["image_size"]],
            "normalize": {"mean": spec["image_mean"], "std": spec["image_std"]},
        },
        "model": {
            "num_classes": 2,
            "weights_file": "head.safetensors",
            "image_size": spec["image_size"],
            "image_mean": spec["image_mean"],
            "image_std": spec["image_std"],
            "backbone_file": "backbone.safetensors",
            "calibrator_mode": calibrator_mode,
            "calibrator_convention": calibrator_convention,
        },
    }
    config_yaml = output_dir / "model_config.yaml"
    config_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = {
        "status": "pass",
        "model_name": model_name,
        "snapshot_dir": str(snapshot),
        "output_dir": str(output_dir),
        "config_json": str(config_path),
        "preprocessor_config_json": str(preprocessor_path),
        "backbone_safetensors": str(backbone_path),
        "head_safetensors": str(head_path),
        "source_head_safetensors": str(head_safetensors),
        "calibrator_mode": calibrator_mode,
        "calibrator_fold": calibrator_fold_report,
        "model_py": str(model_py),
        "model_config_yaml": str(config_yaml),
        "image_mean": spec["image_mean"],
        "image_std": spec["image_std"],
        "image_size": spec["image_size"],
        "hidden_size": spec["hidden_size"],
        "sha256": {
            "config.json": sha256_file(config_path),
            "preprocessor_config.json": sha256_file(preprocessor_path),
            "backbone.safetensors": sha256_file(backbone_path),
            "head.safetensors": sha256_file(head_path),
            "model.py": sha256_file(model_py),
            "model_config.yaml": sha256_file(config_yaml),
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Export an offline DINOv3 frozen-probe package.")
    parser.add_argument("--model-name", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--calibrator", type=Path, default=None)
    parser.add_argument(
        "--calibrator-convention",
        choices=["post_scale_bias", "pre_scale_bias"],
        default="post_scale_bias",
        help="post_scale_bias matches LogitCalibrator: logits / T + bias",
    )
    args = parser.parse_args()
    report = export_package(
        args.model_name,
        args.head,
        args.output_dir,
        revision=args.revision,
        local_files_only=not args.allow_download,
        calibrator_safetensors=args.calibrator,
        calibrator_convention=args.calibrator_convention,
    )
    if args.report:
        write_json(args.report, report)
    print(f"exported offline DINO package: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
