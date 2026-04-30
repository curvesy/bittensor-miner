from __future__ import annotations

import argparse
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

from sn34disc.calibration.logit_calibrator import fit_calibrator
from sn34disc.data.common import manifest_hash, write_json, write_parquet
from sn34disc.evaluation.metrics import compute_binary_metrics, logits_to_probs
from sn34disc.models.dinov3_binary import HEAD_MODES, Dinov3BinaryClassifier, build_processor
from sn34disc.training.determinism import configure_determinism

ResizeStrategy = Literal["center_crop", "squish", "letterbox", "random_resized_crop"]


@dataclass(frozen=True)
class SweepConfig:
    resolutions: list[int]
    resize_strategies: list[str]
    batch_size: int
    seed: int
    max_val_rows: int | None
    max_cal_rows: int | None


def _resize_shorter_side(img: Image.Image, resolution: int) -> Image.Image:
    width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size: {img.size}")
    if width < height:
        new_width = resolution
        new_height = round(height * resolution / width)
    else:
        new_height = resolution
        new_width = round(width * resolution / height)
    return img.resize((new_width, new_height), Image.Resampling.BICUBIC)


def _center_crop(img: Image.Image, resolution: int) -> Image.Image:
    img = _resize_shorter_side(img, resolution)
    width, height = img.size
    left = max(0, (width - resolution) // 2)
    top = max(0, (height - resolution) // 2)
    return img.crop((left, top, left + resolution, top + resolution))


def _squish(img: Image.Image, resolution: int) -> Image.Image:
    return img.resize((resolution, resolution), Image.Resampling.BICUBIC)


def _letterbox(img: Image.Image, resolution: int) -> Image.Image:
    resized = ImageOps.contain(img, (resolution, resolution), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (resolution, resolution), (127, 127, 127))
    left = (resolution - resized.width) // 2
    top = (resolution - resized.height) // 2
    canvas.paste(resized, (left, top))
    return canvas


def _random_resized_crop(img: Image.Image, resolution: int, rng: random.Random) -> Image.Image:
    width, height = img.size
    area = width * height
    for _ in range(10):
        target_area = rng.uniform(0.80, 1.0) * area
        aspect = rng.uniform(3.0 / 4.0, 4.0 / 3.0)
        crop_w = round((target_area * aspect) ** 0.5)
        crop_h = round((target_area / aspect) ** 0.5)
        if 0 < crop_w <= width and 0 < crop_h <= height:
            left = rng.randint(0, width - crop_w)
            top = rng.randint(0, height - crop_h)
            return img.crop((left, top, left + crop_w, top + crop_h)).resize((resolution, resolution), Image.Resampling.BICUBIC)
    return _center_crop(img, resolution)


def resize_for_strategy(
    img: Image.Image,
    resolution: int,
    strategy: ResizeStrategy,
    seed: int = 34,
    sample_id: str = "",
) -> Image.Image:
    img = img.convert("RGB")
    if strategy == "center_crop":
        return _center_crop(img, resolution)
    if strategy == "squish":
        return _squish(img, resolution)
    if strategy == "letterbox":
        return _letterbox(img, resolution)
    if strategy == "random_resized_crop":
        rng = random.Random(f"{seed}:{sample_id}:{resolution}:{strategy}")
        return _random_resized_crop(img, resolution, rng)
    raise ValueError(f"unsupported resize strategy: {strategy}")


class ResolutionDataset(Dataset):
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
        return {
            "image": img,
            "label": int(row["label"]),
            "media_type": str(row["media_type"]),
            "dataset_name": str(row["dataset"]),
            "sample_id": sample_id,
        }


def build_resolution_loader(
    df: pd.DataFrame,
    processor: Any,
    resolution: int,
    strategy: ResizeStrategy,
    batch_size: int,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    dataset = ResolutionDataset(df, resolution, strategy, seed)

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
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": int(num_workers),
        "collate_fn": collate,
        "pin_memory": bool(pin_memory),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


@torch.inference_mode()
def collect_logits(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, pd.DataFrame, float]:
    model.eval()
    logits_all: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    total_inference_ms = 0.0
    total_rows = 0
    for batch in loader:
        pixel_values = batch["pixel_values"].to(device)
        start = time.perf_counter()
        logits = model(pixel_values).float().cpu().numpy()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logits_all.append(logits)
        total_inference_ms += elapsed_ms
        total_rows += len(logits)
        for idx, label in enumerate(batch["labels"].tolist()):
            rows.append(
                {
                    "status": "ok",
                    "label": int(label),
                    "media_type": batch["media_type"][idx],
                    "dataset_name": batch["dataset_name"][idx],
                    "sample_id": batch["sample_id"][idx],
                    "inference_time_ms": elapsed_ms / max(1, len(logits)),
                }
            )
    stacked = np.concatenate(logits_all, axis=0) if logits_all else np.zeros((0, 2), dtype=np.float32)
    return stacked, pd.DataFrame(rows), total_inference_ms / max(1, total_rows)


def _records_with_probs(rows: pd.DataFrame, logits: np.ndarray) -> pd.DataFrame:
    out = rows.copy()
    probs = logits_to_probs(logits)
    out["probs"] = [row.tolist() for row in probs]
    out["predicted"] = probs.argmax(axis=1).astype(int)
    out["correct"] = out["predicted"].to_numpy(dtype=np.int64) == out["label"].to_numpy(dtype=np.int64)
    return out


def _limit_split(df: pd.DataFrame, split: str, max_rows: int | None) -> pd.DataFrame:
    out = df[df["split"].astype(str).eq(split)].copy()
    if max_rows is not None and len(out) > max_rows:
        out = out.groupby("label", group_keys=False).head(max(1, max_rows // 2)).head(max_rows)
    return out.reset_index(drop=True)


def run_resolution_sweep(
    manifest: Path,
    model_name: str,
    head_safetensors: Path,
    output_dir: Path,
    report_path: Path,
    head_mode: str = "cls",
    resolutions: list[int] | None = None,
    resize_strategies: list[str] | None = None,
    batch_size: int = 8,
    seed: int = 34,
    max_val_rows: int | None = None,
    max_cal_rows: int | None = None,
) -> dict[str, Any]:
    if head_mode not in HEAD_MODES:
        raise ValueError(f"head_mode must be one of {HEAD_MODES}")
    resolutions = resolutions or [224, 288, 384, 448, 512]
    resize_strategies = resize_strategies or ["center_crop", "squish", "letterbox", "random_resized_crop"]
    for resolution in resolutions:
        if resolution % 16 != 0:
            raise ValueError(f"resolution must be a multiple of 16 for ViT/16: {resolution}")
    configure_determinism(seed, strict=True)

    df = pd.read_parquet(manifest)
    val_df = _limit_split(df, "val", max_val_rows)
    cal_df = _limit_split(df, "calibration", max_cal_rows)
    if val_df.empty or cal_df.empty:
        raise ValueError("resolution sweep requires non-empty val and calibration splits")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = build_processor(model_name, token=True)
    model = Dinov3BinaryClassifier(model_name, token=True, head_mode=head_mode)
    missing, unexpected = model.head.load_state_dict(load_file(str(head_safetensors), device="cpu"), strict=False)
    if missing or unexpected:
        raise ValueError(f"head load mismatch: missing={missing}, unexpected={unexpected}")
    model.freeze_backbone()
    model.to(device)

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for resolution in resolutions:
        for strategy in resize_strategies:
            cal_loader = build_resolution_loader(cal_df, processor, resolution, strategy, batch_size, seed)
            val_loader = build_resolution_loader(val_df, processor, resolution, strategy, batch_size, seed)
            cal_logits, cal_rows, cal_ms = collect_logits(model, cal_loader, device)
            val_logits, val_rows, val_ms = collect_logits(model, val_loader, device)

            cal_labels = cal_rows["label"].to_numpy(dtype=np.int64)
            val_labels = val_rows["label"].to_numpy(dtype=np.int64)
            calibrator, cal_report = fit_calibrator(cal_logits, cal_labels, use_bias=True)
            with torch.no_grad():
                calibrated_val_logits = calibrator(torch.tensor(val_logits, dtype=torch.float32)).detach().cpu().numpy()
                calibrated_cal_logits = calibrator(torch.tensor(cal_logits, dtype=torch.float32)).detach().cpu().numpy()

            val_before = compute_binary_metrics(
                val_labels,
                logits_to_probs(val_logits),
                val_rows["media_type"].astype(str).to_numpy(),
            ).to_dict()
            val_after = compute_binary_metrics(
                val_labels,
                logits_to_probs(calibrated_val_logits),
                val_rows["media_type"].astype(str).to_numpy(),
            ).to_dict()
            cal_after = compute_binary_metrics(
                cal_labels,
                logits_to_probs(calibrated_cal_logits),
                cal_rows["media_type"].astype(str).to_numpy(),
            ).to_dict()
            records = _records_with_probs(val_rows, calibrated_val_logits)
            records_path = output_dir / f"records_{resolution}_{strategy}.parquet"
            write_parquet(records, records_path)
            results.append(
                {
                    "resolution": int(resolution),
                    "resize_strategy": strategy,
                    "val_before_calibration": val_before,
                    "val_after_calibration": val_after,
                    "calibration_after": cal_after,
                    "calibrator": {
                        "status": cal_report["status"],
                        "temperature": cal_report["temperature"],
                        "bias": cal_report["bias"],
                    },
                    "avg_inference_ms_per_image": float(val_ms),
                    "avg_calibration_ms_per_image": float(cal_ms),
                    "records": str(records_path),
                }
            )

    ranked = sorted(results, key=lambda item: item["val_after_calibration"]["sn34_score"], reverse=True)
    report = {
        "status": "pass",
        "manifest": str(manifest),
        "manifest_sha256": manifest_hash(manifest),
        "model_name": model_name,
        "head_safetensors": str(head_safetensors),
        "head_mode": head_mode,
        "device": str(device),
        "config": asdict(SweepConfig(resolutions, resize_strategies, batch_size, seed, max_val_rows, max_cal_rows)),
        "best": ranked[0] if ranked else None,
        "results": ranked,
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="C.2.0 resolution and resize-strategy sweep with per-resolution calibration.")
    parser.add_argument("--manifest", type=Path, default=Path("sn34_discriminator/artifacts/manifests/block_b2_candidate_image_splits_size_safe.parquet"))
    parser.add_argument("--model-name", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    parser.add_argument("--head-safetensors", type=Path, required=True)
    parser.add_argument("--head-mode", choices=HEAD_MODES, default="cls")
    parser.add_argument("--output-dir", type=Path, default=Path("sn34_discriminator/artifacts/reports/resolution_sweep"))
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/resolution_sweep_report.json"))
    parser.add_argument("--resolutions", type=int, nargs="+", default=[224, 288, 384, 448, 512])
    parser.add_argument(
        "--resize-strategies",
        nargs="+",
        choices=("center_crop", "squish", "letterbox", "random_resized_crop"),
        default=["center_crop", "squish", "letterbox", "random_resized_crop"],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--max-val-rows", type=int)
    parser.add_argument("--max-cal-rows", type=int)
    args = parser.parse_args()
    report = run_resolution_sweep(
        manifest=args.manifest,
        model_name=args.model_name,
        head_safetensors=args.head_safetensors,
        output_dir=args.output_dir,
        report_path=args.report,
        head_mode=args.head_mode,
        resolutions=args.resolutions,
        resize_strategies=args.resize_strategies,
        batch_size=args.batch_size,
        seed=args.seed,
        max_val_rows=args.max_val_rows,
        max_cal_rows=args.max_cal_rows,
    )
    best = report["best"]
    print(
        "resolution_sweep "
        f"{report['status']}: best={best['resolution']}:{best['resize_strategy']} "
        f"sn34={best['val_after_calibration']['sn34_score']:.6f} "
        f"brier={best['val_after_calibration']['brier']:.6f} "
        f"ms={best['avg_inference_ms_per_image']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
