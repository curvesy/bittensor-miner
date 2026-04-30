from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoConfig, AutoImageProcessor, AutoModel

from sn34disc.models.dinov3_binary import Dinov3BinaryClassifier
from sn34disc.packaging.common import load_json, load_model_module, load_yaml, package_required_paths, write_json


DTYPE_TOLERANCES = {
    "fp32": 1e-3,
    "bf16": 5e-3,
}


def _resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path, Path.cwd().parent / path, path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path.cwd() / path


def _load_training_report(model_run_dir: Path) -> dict[str, Any]:
    report_path = model_run_dir / "train_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"missing train_report.json: {report_path}")
    return load_json(report_path)


def _load_head_state(head_path: Path) -> dict[str, torch.Tensor]:
    state = load_file(str(head_path), device="cpu")
    if all(key.startswith("head.") for key in state):
        return {key.removeprefix("head."): value for key, value in state.items()}
    return state


class _OfflineDinov3TrainingProbe(nn.Module):
    def __init__(self, backbone_dir: Path, head_path: Path, num_classes: int = 2):
        super().__init__()
        config = AutoConfig.from_pretrained(str(backbone_dir), local_files_only=True)
        self.backbone = AutoModel.from_config(config)
        backbone_file = backbone_dir / "backbone.safetensors"
        if not backbone_file.exists():
            backbone_file = backbone_dir / "model.safetensors"
        if not backbone_file.exists():
            raise FileNotFoundError(f"missing local backbone weights in {backbone_dir}")
        self.backbone.load_state_dict(load_file(str(backbone_file), device="cpu"), strict=True)
        hidden = int(config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(0.0),
            nn.Linear(hidden, int(num_classes)),
        )
        self.head.load_state_dict(_load_head_state(head_path), strict=True)
        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=pixel_values)
        pooled = outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else outputs.last_hidden_state[:, 0]
        return self.head(pooled)


class _CalibratedModel(nn.Module):
    def __init__(self, model: nn.Module, temperature: float, bias: list[float]):
        super().__init__()
        self.model = model
        self.register_buffer("temperature", torch.tensor(float(temperature), dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(bias, dtype=torch.float32).view(1, -1))

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        logits = self.model(pixel_values)
        return logits.float() / self.temperature.to(logits.device) + self.bias.to(logits.device)


def _latest_locked_calibrator(train_report: dict[str, Any]) -> dict[str, Any] | None:
    history = train_report.get("history")
    if not isinstance(history, list) or not history:
        return None
    locked_eval = history[-1].get("locked_eval")
    if not isinstance(locked_eval, dict):
        return None
    calibrator = locked_eval.get("calibrator")
    return calibrator if isinstance(calibrator, dict) else None


def _load_training_model(
    train_report: dict[str, Any],
    head_path: Path,
    device: torch.device,
    training_backbone_dir: Path | None = None,
) -> torch.nn.Module:
    model_name = str(train_report["model_name"])
    head_mode = str(train_report.get("head_mode", "cls"))
    tuning_mode = str(train_report.get("tuning_mode", "frozen"))
    trainable_safetensors = train_report.get("trainable_safetensors")
    if training_backbone_dir is not None:
        if head_mode == "cls":
            model = _OfflineDinov3TrainingProbe(training_backbone_dir, head_path=head_path)
        else:
            model = Dinov3BinaryClassifier(
                model_name,
                token=True,
                head_mode=head_mode,
                l2_normalize_features=tuning_mode in {"layernorm", "frozen_with_metric_head"},
            )
            model.configure_tuning_mode(tuning_mode)
            state_path = _resolve_path(trainable_safetensors) if trainable_safetensors else head_path
            state = load_file(str(state_path), device="cpu")
            missing, unexpected = model.load_state_dict(state, strict=False)
            if unexpected:
                raise RuntimeError(f"trainable state mismatch: unexpected={unexpected}")
        model.eval().to(device)
        calibrator = _latest_locked_calibrator(train_report)
        if calibrator is not None:
            model = _CalibratedModel(
                model,
                temperature=float(calibrator["temperature"]),
                bias=[float(v) for v in calibrator["bias"]],
            ).eval().to(device)
        return model

    model = Dinov3BinaryClassifier(
        model_name,
        token=True,
        head_mode=head_mode,
        l2_normalize_features=tuning_mode in {"layernorm", "frozen_with_metric_head"},
    )
    model.configure_tuning_mode(tuning_mode)
    if trainable_safetensors and head_mode != "cls":
        state = load_file(str(_resolve_path(trainable_safetensors)), device="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"trainable state mismatch: unexpected={unexpected}")
    else:
        model.freeze_backbone()
        missing, unexpected = model.head.load_state_dict(_load_head_state(head_path), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"head state mismatch: missing={missing}, unexpected={unexpected}")
    model.eval().to(device)
    calibrator = _latest_locked_calibrator(train_report)
    if calibrator is not None:
        model = _CalibratedModel(
            model,
            temperature=float(calibrator["temperature"]),
            bias=[float(v) for v in calibrator["bias"]],
        ).eval().to(device)
    return model


def _build_processor(model_name: str, processor_dir: Path | None) -> Any:
    if processor_dir is not None:
        return AutoImageProcessor.from_pretrained(str(processor_dir), local_files_only=True)
    return AutoImageProcessor.from_pretrained(model_name, token=True)


def _load_package_model(package_dir: Path, device: torch.device) -> torch.nn.Module:
    config_path, model_py, weights_path = package_required_paths(package_dir)
    config = load_yaml(config_path)
    module = load_model_module(model_py)
    model_config = dict(config.get("model", {}))
    model_config.pop("weights_file", None)
    model = module.load_model(str(weights_path), **model_config)
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"load_model() must return torch.nn.Module, got {type(model)!r}")
    model.eval()
    model.to(device)
    return model


def _balanced_sample(df: pd.DataFrame, num_images: int, seed: int) -> pd.DataFrame:
    if "label" not in df.columns:
        return df.sort_values("sample_id").head(num_images).copy()

    rng = np.random.default_rng(seed)
    sampled: list[pd.DataFrame] = []
    sampled_indices: set[int] = set()
    labels = sorted(int(label) for label in df["label"].dropna().unique())
    per_label = max(1, num_images // max(1, len(labels)))
    for label in labels:
        part = df[df["label"].astype(int) == label]
        if part.empty:
            continue
        take = min(per_label, len(part))
        part_sample = part.sample(n=take, random_state=int(rng.integers(0, 2**31 - 1)))
        sampled_indices.update(int(idx) for idx in part_sample.index)
        sampled.append(part_sample)

    out = pd.concat(sampled, ignore_index=True) if sampled else df.head(0).copy()
    if len(out) < num_images:
        remaining = df.drop(index=list(sampled_indices), errors="ignore")
        if not remaining.empty:
            out = pd.concat(
                [
                    out,
                    remaining.sample(
                        n=min(num_images - len(out), len(remaining)),
                        random_state=int(rng.integers(0, 2**31 - 1)),
                    ),
                ],
                ignore_index=True,
            )
    sort_cols = [col for col in ["label", "dataset", "sample_id"] if col in out.columns]
    return out.sort_values(sort_cols).head(num_images).reset_index(drop=True)


def _select_rows(manifest_path: Path, split: str, num_images: int, seed: int) -> pd.DataFrame:
    df = pd.read_parquet(manifest_path)
    if "split" in df.columns:
        df = df[df["split"] == split].copy()
    if df.empty:
        raise ValueError(f"no manifest rows available for split={split!r}: {manifest_path}")
    if "local_path" not in df.columns:
        raise ValueError(f"manifest must contain local_path: {manifest_path}")
    if "sample_id" not in df.columns:
        df["sample_id"] = df["local_path"].astype(str)
    return _balanced_sample(df, num_images=num_images, seed=seed)


def _load_images(rows: pd.DataFrame, input_size: int) -> tuple[list[Image.Image], torch.Tensor]:
    images: list[Image.Image] = []
    tensors: list[torch.Tensor] = []
    resample = Image.Resampling.BICUBIC
    for row in rows.itertuples(index=False):
        path = _resolve_path(getattr(row, "local_path"))
        image = Image.open(path).convert("RGB").resize((input_size, input_size), resample=resample)
        images.append(image)
        array = np.array(image, dtype=np.uint8, copy=True)
        tensors.append(torch.from_numpy(array).permute(2, 0, 1).contiguous())
    return images, torch.stack(tensors, dim=0)


def _autocast_context(device: torch.device, dtype_name: str) -> Any:
    if dtype_name == "fp32":
        return nullcontext()
    if dtype_name == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    raise ValueError(f"unsupported dtype: {dtype_name}")


@torch.inference_mode()
def _run_training_logits(
    model: torch.nn.Module,
    processor: Any,
    images: list[Image.Image],
    device: torch.device,
    dtype_name: str,
    disable_processor_resize: bool = False,
) -> torch.Tensor:
    if disable_processor_resize:
        enc = processor(
            images=images,
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        )
    else:
        enc = processor(images=images, return_tensors="pt")
    pixel_values = enc["pixel_values"].to(device)
    with _autocast_context(device, dtype_name):
        return model(pixel_values).detach().float().cpu()


@torch.inference_mode()
def _run_package_logits(
    model: torch.nn.Module,
    uint8_batch: torch.Tensor,
    device: torch.device,
    dtype_name: str,
) -> torch.Tensor:
    batch = uint8_batch.to(device)
    with _autocast_context(device, dtype_name):
        return model(batch).detach().float().cpu()


def _compare_logits(train_logits: torch.Tensor, package_logits: torch.Tensor, dtype_name: str) -> dict[str, Any]:
    diff = (train_logits - package_logits).abs()
    train_pred = train_logits.argmax(dim=1)
    package_pred = package_logits.argmax(dim=1)
    tolerance = DTYPE_TOLERANCES[dtype_name]
    max_abs_diff = float(diff.max().item())
    mean_abs_diff = float(diff.mean().item())
    prediction_agreement = float((train_pred == package_pred).float().mean().item())
    status = "pass" if max_abs_diff <= tolerance and prediction_agreement == 1.0 else "fail"
    return {
        "dtype": dtype_name,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "prediction_agreement": prediction_agreement,
        "tolerance": tolerance,
        "status": status,
    }


def validate_train_package_parity(
    manifest_path: Path,
    package_dir: Path,
    model_run_dir: Path,
    report_path: Path,
    split: str = "val",
    num_images: int = 32,
    input_size: int | None = None,
    dtypes: tuple[str, ...] = ("fp32", "bf16"),
    device_name: str = "auto",
    seed: int = 34,
    training_backbone_dir: Path | None = None,
    processor_dir: Path | None = None,
) -> dict[str, Any]:
    train_report = _load_training_report(model_run_dir)
    model_name = str(train_report["model_name"])
    head_path = _resolve_path(train_report.get("head_safetensors", model_run_dir / "frozen_probe_head.safetensors"))
    if input_size is None:
        locked_config = train_report.get("locked_eval_config")
        if isinstance(locked_config, dict) and "resolution" in locked_config:
            input_size = int(locked_config["resolution"])
        else:
            input_size = int(train_report.get("image_size", 224))

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    rows = _select_rows(manifest_path, split=split, num_images=num_images, seed=seed)
    images, uint8_batch = _load_images(rows, input_size=input_size)
    if training_backbone_dir is None and (package_dir / "backbone.safetensors").exists():
        training_backbone_dir = package_dir
    if processor_dir is None and (package_dir / "preprocessor_config.json").exists():
        processor_dir = package_dir

    processor = _build_processor(model_name, processor_dir=processor_dir)
    training_model = _load_training_model(
        train_report,
        head_path=head_path,
        device=device,
        training_backbone_dir=training_backbone_dir,
    )
    package_model = _load_package_model(package_dir, device=device)

    dtype_results: list[dict[str, Any]] = []
    disable_processor_resize = input_size != int(train_report.get("image_size", input_size))
    for dtype_name in dtypes:
        if dtype_name not in DTYPE_TOLERANCES:
            raise ValueError(f"unsupported dtype {dtype_name!r}; expected one of {sorted(DTYPE_TOLERANCES)}")
        train_logits = _run_training_logits(
            training_model,
            processor,
            images,
            device,
            dtype_name,
            disable_processor_resize=disable_processor_resize,
        )
        package_logits = _run_package_logits(package_model, uint8_batch, device, dtype_name)
        dtype_results.append(_compare_logits(train_logits, package_logits, dtype_name))

    bf16_required = "bf16" in dtypes
    status = "pass" if all(row["status"] == "pass" for row in dtype_results) else "fail"
    report = {
        "status": status,
        "manifest_path": str(manifest_path),
        "package_dir": str(package_dir),
        "model_run_dir": str(model_run_dir),
        "model_name": model_name,
        "head_safetensors": str(head_path),
        "training_backbone_dir": None if training_backbone_dir is None else str(training_backbone_dir),
        "processor_dir": None if processor_dir is None else str(processor_dir),
        "split": split,
        "num_images": int(len(rows)),
        "input_size": int(input_size),
        "disable_processor_resize": bool(disable_processor_resize),
        "device": str(device),
        "bf16_required": bf16_required,
        "dtype_results": dtype_results,
        "sample_ids": rows["sample_id"].astype(str).tolist(),
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate parity between the DINO training processor path and exported BitMind package model.py path."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--model-run-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-images", type=int, default=32)
    parser.add_argument("--input-size", type=int)
    parser.add_argument("--dtypes", nargs="+", default=["fp32", "bf16"], choices=sorted(DTYPE_TOLERANCES))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--training-backbone-dir", type=Path)
    parser.add_argument("--processor-dir", type=Path)
    args = parser.parse_args()
    report = validate_train_package_parity(
        manifest_path=args.manifest,
        package_dir=args.package_dir,
        model_run_dir=args.model_run_dir,
        report_path=args.report,
        split=args.split,
        num_images=args.num_images,
        input_size=args.input_size,
        dtypes=tuple(args.dtypes),
        device_name=args.device,
        seed=args.seed,
        training_backbone_dir=args.training_backbone_dir,
        processor_dir=args.processor_dir,
    )
    print(f"train-package parity {report['status']}: {args.report}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
