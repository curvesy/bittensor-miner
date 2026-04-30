from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter, ImageEnhance
from safetensors.torch import load_file

from sn34disc.calibration.logit_calibrator import fit_calibrator
from sn34disc.data.common import manifest_hash, write_json, write_parquet
from sn34disc.evaluation.metrics import compute_binary_metrics, logits_to_probs
from sn34disc.evaluation.resolution_sweep import (
    ResizeStrategy,
    build_resolution_loader,
    collect_logits,
    resize_for_strategy,
)
from sn34disc.models.dinov3_binary import HEAD_MODES, TUNING_MODES, Dinov3BinaryClassifier, build_processor
from sn34disc.training.determinism import configure_determinism


def _limit_df(df: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    if max_rows is None or len(df) <= max_rows:
        return df.reset_index(drop=True)
    if "label" not in df.columns:
        return df.head(max_rows).reset_index(drop=True)
    per_label = max(1, max_rows // max(1, df["label"].nunique()))
    return df.groupby("label", group_keys=False).head(per_label).head(max_rows).reset_index(drop=True)


def _load_calibration_df(manifest: Path, max_cal_rows: int | None) -> pd.DataFrame:
    df = pd.read_parquet(manifest)
    cal = df[df["split"].astype(str).eq("calibration")].copy()
    if cal.empty:
        raise ValueError(f"manifest has no calibration split: {manifest}")
    return _limit_df(cal, max_cal_rows)


def _records_with_probs(rows: pd.DataFrame, logits: np.ndarray) -> pd.DataFrame:
    out = rows.copy()
    probs = logits_to_probs(logits)
    out["probs"] = [row.tolist() for row in probs]
    out["predicted"] = probs.argmax(axis=1).astype(int)
    out["correct"] = out["predicted"].to_numpy(dtype=np.int64) == out["label"].to_numpy(dtype=np.int64)
    return out


def _bootstrap_sn34(
    labels: np.ndarray,
    probs: np.ndarray,
    media_type: np.ndarray,
    n_resamples: int,
    seed: int,
) -> dict[str, float] | None:
    if n_resamples <= 0 or len(labels) < 2:
        return None
    rng = np.random.default_rng(seed)
    scores: list[float] = []
    n = len(labels)
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        metrics = compute_binary_metrics(labels[idx], probs[idx], media_type[idx]).to_dict()
        scores.append(float(metrics["sn34_score"]))
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "n_resamples": int(n_resamples),
        "median": float(np.percentile(arr, 50.0)),
        "p2_5": float(np.percentile(arr, 2.5)),
        "p97_5": float(np.percentile(arr, 97.5)),
    }


class DistortedResolutionDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, resolution: int, strategy: ResizeStrategy, seed: int = 34):
        self.df = df.reset_index(drop=True)
        self.resolution = int(resolution)
        self.strategy = strategy
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        sample_id = str(row["sample_id"])
        img = Image.open(row["local_path"]).convert("RGB")
        img = resize_for_strategy(img, self.resolution, self.strategy, self.seed, sample_id)
        img = img.filter(ImageFilter.GaussianBlur(radius=1.0))
        width, height = img.size
        small = img.resize((max(1, width // 2), max(1, height // 2)), Image.Resampling.BILINEAR)
        img = small.resize((width, height), Image.Resampling.BILINEAR)
        img = ImageEnhance.Contrast(img).enhance(0.95)
        return {
            "image": img,
            "label": int(row["label"]),
            "media_type": str(row.get("media_type", "")),
            "dataset_name": str(row.get("dataset", "")),
            "sample_id": sample_id,
        }


def build_distorted_loader(
    df: pd.DataFrame,
    processor: Any,
    resolution: int,
    strategy: ResizeStrategy,
    batch_size: int,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> torch.utils.data.DataLoader:
    dataset = DistortedResolutionDataset(df, resolution, strategy, seed)

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        enc = processor(
            images=[item["image"] for item in items],
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        )
        return {
            "pixel_values": enc["pixel_values"],
            "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
            "media_type": [item["media_type"] for item in items],
            "dataset_name": [item["dataset_name"] for item in items],
            "sample_id": [item["sample_id"] for item in items],
        }

    kwargs: dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": int(num_workers),
        "collate_fn": collate,
        "pin_memory": bool(pin_memory),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return torch.utils.data.DataLoader(dataset, **kwargs)


def _load_model(
    model_name: str,
    trainable_safetensors: Path,
    head_mode: str,
    tuning_mode: str,
    device: torch.device,
) -> Dinov3BinaryClassifier:
    if head_mode not in HEAD_MODES:
        raise ValueError(f"head_mode must be one of {HEAD_MODES}")
    if tuning_mode not in TUNING_MODES:
        raise ValueError(f"tuning_mode must be one of {TUNING_MODES}")
    model = Dinov3BinaryClassifier(
        model_name,
        token=True,
        head_mode=head_mode,
        l2_normalize_features=tuning_mode in {"layernorm", "frozen_with_metric_head"},
    )
    model.configure_tuning_mode(tuning_mode)
    state = load_file(str(trainable_safetensors), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected keys while loading trainable params: {unexpected}")
    if not missing:
        raise ValueError("expected frozen-backbone keys to be missing when loading trainable params only")
    model.to(device)
    model.eval()
    return model


def run_multislice_eval(
    manifest: Path,
    slice_dir: Path,
    model_name: str,
    trainable_safetensors: Path,
    output_dir: Path,
    report_path: Path,
    head_mode: str = "mil_topk",
    tuning_mode: str = "layernorm",
    resolution: int = 288,
    resize_strategy: ResizeStrategy = "squish",
    batch_size: int = 4,
    seed: int = 34,
    max_cal_rows: int | None = None,
    max_slice_rows: int | None = None,
    bootstrap_resamples: int = 1000,
    num_workers: int = 0,
) -> dict[str, Any]:
    configure_determinism(seed, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    processor = build_processor(model_name, token=True)
    model = _load_model(model_name, trainable_safetensors, head_mode, tuning_mode, device)

    cal_df = _load_calibration_df(manifest, max_cal_rows)
    cal_loader = build_resolution_loader(
        cal_df,
        processor,
        resolution,
        resize_strategy,
        batch_size,
        seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    cal_logits, cal_rows, cal_ms = collect_logits(model, cal_loader, device)
    cal_labels = cal_rows["label"].to_numpy(dtype=np.int64)
    calibrator, cal_report = fit_calibrator(cal_logits, cal_labels, use_bias=True)
    with torch.no_grad():
        calibrated_cal_logits = calibrator(torch.tensor(cal_logits, dtype=torch.float32)).detach().cpu().numpy()
    cal_metrics = compute_binary_metrics(
        cal_labels,
        logits_to_probs(calibrated_cal_logits),
        cal_rows["media_type"].astype(str).to_numpy(),
    ).to_dict()

    output_dir.mkdir(parents=True, exist_ok=True)
    slice_reports: dict[str, Any] = {}
    for slice_path in sorted(slice_dir.glob("val_*.parquet")):
        slice_name = slice_path.stem
        df = _limit_df(pd.read_parquet(slice_path), max_slice_rows)
        if df.empty:
            slice_reports[slice_name] = {"status": "skip", "reason": "empty slice", "rows": 0}
            continue
        if slice_name == "val_distorted":
            loader = build_distorted_loader(
                df,
                processor,
                resolution,
                resize_strategy,
                batch_size,
                seed,
                num_workers,
                pin_memory,
            )
        else:
            loader = build_resolution_loader(
                df,
                processor,
                resolution,
                resize_strategy,
                batch_size,
                seed,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
        logits, rows, avg_ms = collect_logits(model, loader, device)
        labels = rows["label"].to_numpy(dtype=np.int64)
        with torch.no_grad():
            calibrated_logits = calibrator(torch.tensor(logits, dtype=torch.float32)).detach().cpu().numpy()
        probs = logits_to_probs(calibrated_logits)
        metrics = compute_binary_metrics(labels, probs, rows["media_type"].astype(str).to_numpy()).to_dict()
        records = _records_with_probs(rows, calibrated_logits)
        records_path = output_dir / f"{slice_name}_records.parquet"
        write_parquet(records, records_path)
        slice_reports[slice_name] = {
            "status": "pass",
            "rows": int(len(rows)),
            "metrics": metrics,
            "bootstrap_sn34": _bootstrap_sn34(
                labels,
                probs,
                rows["media_type"].astype(str).to_numpy(),
                bootstrap_resamples,
                seed,
            ),
            "avg_inference_ms_per_image": float(avg_ms),
            "records": str(records_path),
        }

    report = {
        "status": "pass",
        "manifest": str(manifest),
        "manifest_sha256": manifest_hash(manifest),
        "slice_dir": str(slice_dir),
        "model_name": model_name,
        "trainable_safetensors": str(trainable_safetensors),
        "head_mode": head_mode,
        "tuning_mode": tuning_mode,
        "resolution": int(resolution),
        "resize_strategy": resize_strategy,
        "device": str(device),
        "calibrator": {
            "status": cal_report["status"],
            "temperature": cal_report["temperature"],
            "bias": cal_report["bias"],
        },
        "calibration_after": cal_metrics,
        "avg_calibration_ms_per_image": float(cal_ms),
        "slices": slice_reports,
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a locked candidate on B.2 validation slices.")
    parser.add_argument("--manifest", type=Path, default=Path("sn34_discriminator/artifacts/manifests/block_b2_candidate_image_splits_size_safe.parquet"))
    parser.add_argument("--slice-dir", type=Path, default=Path("sn34_discriminator/artifacts/manifests/validation_slices"))
    parser.add_argument("--model-name", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    parser.add_argument("--trainable-safetensors", type=Path, required=True)
    parser.add_argument("--head-mode", choices=HEAD_MODES, default="mil_topk")
    parser.add_argument("--tuning-mode", choices=TUNING_MODES, default="layernorm")
    parser.add_argument("--resolution", type=int, default=288)
    parser.add_argument("--resize-strategy", choices=("center_crop", "squish", "letterbox", "random_resized_crop"), default="squish")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--max-cal-rows", type=int)
    parser.add_argument("--max-slice-rows", type=int)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("sn34_discriminator/artifacts/reports/multislice_eval"))
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/multislice_eval_report.json"))
    args = parser.parse_args()
    report = run_multislice_eval(
        manifest=args.manifest,
        slice_dir=args.slice_dir,
        model_name=args.model_name,
        trainable_safetensors=args.trainable_safetensors,
        output_dir=args.output_dir,
        report_path=args.report,
        head_mode=args.head_mode,
        tuning_mode=args.tuning_mode,
        resolution=args.resolution,
        resize_strategy=args.resize_strategy,
        batch_size=args.batch_size,
        seed=args.seed,
        max_cal_rows=args.max_cal_rows,
        max_slice_rows=args.max_slice_rows,
        bootstrap_resamples=args.bootstrap_resamples,
        num_workers=args.num_workers,
    )
    print(f"multislice_eval {report['status']} slices={len(report['slices'])} report={args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
