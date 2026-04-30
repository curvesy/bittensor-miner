from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from textwrap import dedent
from typing import Any

import yaml
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoImageProcessor

from sn34disc.packaging.common import sha256_file, write_json


def _resolve_report_path(path_value: str | Path, train_report_path: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute() and path.exists():
        return path
    candidates = [
        path,
        train_report_path.parent / path,
        Path.cwd() / path,
        Path.cwd().parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


MODEL_TEMPLATE = r'''import math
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
        return logits.float() / self.calibrator_temperature.to(logits.device) + self.calibrator_bias.to(logits.device)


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
'''


def _copy_snapshot_file(snapshot_dir: Path, name: str, destination: Path) -> Path:
    source = snapshot_dir / name
    if not source.exists():
        raise FileNotFoundError(f"missing snapshot file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def _inspect_snapshot(snapshot_dir: Path) -> dict[str, Any]:
    processor = AutoImageProcessor.from_pretrained(str(snapshot_dir), local_files_only=True)
    config = AutoConfig.from_pretrained(str(snapshot_dir), local_files_only=True)
    return {
        "image_mean": list(processor.image_mean),
        "image_std": list(processor.image_std),
        "hidden_size": int(config.hidden_size),
        "num_register_tokens": int(config.to_dict().get("num_register_tokens", 0) or 0),
    }


def _latest_locked_eval(train_report: dict[str, Any]) -> dict[str, Any]:
    history = train_report.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("train_report history is empty")
    locked = history[-1].get("locked_eval")
    if not isinstance(locked, dict):
        raise ValueError("latest history entry has no locked_eval")
    return locked


def _load_train_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        report = json.load(f)
    if not isinstance(report, dict):
        raise ValueError(f"train report must be a JSON object: {path}")
    return report


def export_candidate_package(
    train_report_path: Path,
    output_dir: Path,
    revision: str | None = None,
    token: bool | str = True,
    local_files_only: bool = True,
) -> dict[str, Any]:
    train_report_path = Path(train_report_path)
    train_report = _load_train_report(train_report_path)
    locked_eval = _latest_locked_eval(train_report)
    if train_report.get("head_mode") != "mil_topk":
        raise ValueError("candidate exporter currently expects head_mode=mil_topk")
    if train_report.get("tuning_mode") != "layernorm":
        raise ValueError("candidate exporter currently expects tuning_mode=layernorm")
    model_name = str(train_report["model_name"])
    trainable_path = _resolve_report_path(str(train_report["trainable_safetensors"]), train_report_path)
    if not trainable_path.exists():
        raise FileNotFoundError(f"missing trainable safetensors: {trainable_path}")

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
    trainable_out = output_dir / "trainable_params.safetensors"
    shutil.copy2(trainable_path, trainable_out)

    model_py = output_dir / "model.py"
    model_py.write_text(MODEL_TEMPLATE, encoding="utf-8")

    calibrator = locked_eval["calibrator"]
    resolution = int(locked_eval["resolution"])
    resize_strategy = str(locked_eval["resize_strategy"])
    if resize_strategy != "squish":
        raise ValueError(f"candidate exporter expects squish resize, got {resize_strategy!r}")
    config = {
        "name": output_dir.name,
        "version": "0.1.0",
        "modality": "image",
        "dtype": "bfloat16",
        "preprocessing": {
            "resize": [resolution, resolution],
            "resize_strategy": "squish",
            "normalize": {"mean": spec["image_mean"], "std": spec["image_std"]},
        },
        "model": {
            "num_classes": 2,
            "weights_file": "trainable_params.safetensors",
            "image_size": resolution,
            "image_mean": spec["image_mean"],
            "image_std": spec["image_std"],
            "backbone_file": "backbone.safetensors",
            "head_mode": "mil_topk",
            "tuning_mode": "layernorm",
            "topk_fraction": 0.10,
            "min_topk": 8,
            "calibrator_mode": "embedded_forward",
            "calibrator_convention": "post_scale_bias",
            "calibrator_temperature": float(calibrator["temperature"]),
            "calibrator_bias": [float(v) for v in calibrator["bias"]],
        },
    }
    config_yaml = output_dir / "model_config.yaml"
    config_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = {
        "status": "pass",
        "stage": "Block D export",
        "train_report": str(train_report_path),
        "train_report_sha256": sha256_file(train_report_path),
        "model_name": model_name,
        "snapshot_dir": str(snapshot),
        "output_dir": str(output_dir),
        "config_json": str(config_path),
        "preprocessor_config_json": str(preprocessor_path),
        "backbone_safetensors": str(backbone_path),
        "trainable_safetensors": str(trainable_out),
        "source_trainable_safetensors": str(trainable_path),
        "model_py": str(model_py),
        "model_config_yaml": str(config_yaml),
        "locked_config": {
            "resolution": resolution,
            "resize_strategy": resize_strategy,
            "head_mode": "mil_topk",
            "tuning_mode": "layernorm",
            "calibrator_mode": "embedded_forward",
            "calibrator_temperature": float(calibrator["temperature"]),
            "calibrator_bias": [float(v) for v in calibrator["bias"]],
        },
        "sha256": {
            "config.json": sha256_file(config_path),
            "preprocessor_config.json": sha256_file(preprocessor_path),
            "backbone.safetensors": sha256_file(backbone_path),
            "trainable_params.safetensors": sha256_file(trainable_out),
            "model.py": sha256_file(model_py),
            "model_config.yaml": sha256_file(config_yaml),
        },
        "package_size_bytes_unzipped": sum(p.stat().st_size for p in output_dir.iterdir() if p.is_file()),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the locked DINOv3-L mil_topk LayerNorm candidate package.")
    parser.add_argument("--train-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    report = export_candidate_package(
        train_report_path=args.train_report,
        output_dir=args.output_dir,
        revision=args.revision,
        local_files_only=not args.allow_download,
    )
    if args.report:
        write_json(args.report, report)
    print(f"exported candidate package: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
