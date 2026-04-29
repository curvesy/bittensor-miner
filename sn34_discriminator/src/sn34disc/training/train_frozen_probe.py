from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset

from sn34disc.data.common import manifest_hash, write_json, write_parquet
from sn34disc.data.manifest_policy import DEFAULT_C2_SPLIT_MANIFEST, validate_training_manifest
from sn34disc.evaluation.metrics import compute_binary_metrics
from sn34disc.models.dinov3_binary import HEAD_MODES, Dinov3BinaryClassifier, build_processor, inspect_backbone
from sn34disc.training.determinism import (
    configure_determinism,
    determinism_report,
    make_dataloader_generator,
    make_worker_init_fn,
)
from sn34disc.training.losses import ce_plus_brier_loss


def build_adamw_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        if name.endswith(".bias") or "norm" in lower or "register" in lower:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": float(weight_decay), "group_name": "decay"},
        {"params": no_decay, "weight_decay": 0.0, "group_name": "no_decay"},
    ]


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, int(total_steps))
    warmup_steps = min(max(0, int(warmup_steps)), total_steps)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _maybe_start_mlflow(enabled: bool, output_dir: Path, params: dict[str, Any]) -> Any:
    if not enabled:
        return None
    try:
        import mlflow  # type: ignore[import-not-found]
        from mlflow.tracking import MlflowClient  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("MLflow tracking requested but mlflow is not installed") from exc
    tracking_db = output_dir / "mlflow.db"
    artifact_root = output_dir / "mlartifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{tracking_db.resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_name = "sn34_dino_frozen_probe"
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        client.create_experiment(experiment_name, artifact_location=artifact_root.resolve().as_uri())
    mlflow.set_experiment(experiment_name)
    run = mlflow.start_run()
    mlflow.log_params(params)
    return mlflow, run


def _mlflow_log_metrics(mlflow_state: Any, prefix: str, metrics: dict[str, Any], step: int) -> None:
    if mlflow_state is None:
        return
    mlflow, _ = mlflow_state
    numeric = {f"{prefix}_{k}": float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and v == v}
    mlflow.log_metrics(numeric, step=step)


def _mlflow_end(mlflow_state: Any, output_dir: Path) -> None:
    if mlflow_state is None:
        return
    mlflow, _ = mlflow_state
    report = output_dir / "train_report.json"
    if report.exists():
        mlflow.log_artifact(str(report))
    mlflow.end_run()


class ManifestImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        image = Image.open(row["local_path"]).convert("RGB")
        return {
            "image": image,
            "label": int(row["label"]),
            "dataset": str(row["dataset"]),
            "media_type": str(row["media_type"]),
            "generator_model": None if pd.isna(row.get("generator_model")) else str(row.get("generator_model")),
            "iso_week": None if pd.isna(row.get("gasstation_week")) else str(row.get("gasstation_week")),
            "sample_id": str(row["sample_id"]),
        }


def build_dataloader(
    df: pd.DataFrame,
    processor: Any,
    batch_size: int,
    shuffle: bool,
    seed: int = 34,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    dataset = ManifestImageDataset(df)

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        images = [item["image"] for item in items]
        enc = processor(images=images, return_tensors="pt")
        return {
            "pixel_values": enc["pixel_values"],
            "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
            "dataset_name": [item["dataset"] for item in items],
            "media_type": [item["media_type"] for item in items],
            "generator_model": [item["generator_model"] for item in items],
            "iso_week": [item["iso_week"] for item in items],
            "sample_id": [item["sample_id"] for item in items],
        }

    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": int(num_workers),
        "collate_fn": collate,
        "generator": make_dataloader_generator(seed),
        "worker_init_fn": make_worker_init_fn(seed),
        "pin_memory": bool(pin_memory),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in loader:
        start = time.perf_counter()
        logits = model(batch["pixel_values"].to(device))
        elapsed = (time.perf_counter() - start) * 1000.0
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        labels = batch["labels"].cpu().numpy()
        for i in range(len(labels)):
            rows.append(
                {
                    "status": "ok",
                    "label": int(labels[i]),
                    "predicted": int(preds[i]),
                    "probs": probs[i].tolist(),
                    "correct": bool(preds[i] == labels[i]),
                    "dataset_name": batch["dataset_name"][i],
                    "media_type": batch["media_type"][i],
                    "generator_model": batch["generator_model"][i],
                    "iso_week": batch["iso_week"][i],
                    "sample_id": batch["sample_id"][i],
                    "inference_time_ms": elapsed / max(1, len(labels)),
                }
            )
    df = pd.DataFrame(rows)
    metrics = compute_binary_metrics(
        df["label"].to_numpy(dtype=np.int64),
        np.vstack(df["probs"].map(np.asarray).to_numpy()),
        df["media_type"].astype(str).to_numpy(),
    ).to_dict()
    return metrics, df


def save_head_safetensors(model: Dinov3BinaryClassifier, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.head.state_dict().items()}
    save_file(state, str(output))


def train(
    manifest_path: Path,
    model_name: str,
    output_dir: Path,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 34,
    enable_mlflow: bool = False,
    allow_deprecated_manifest: bool = False,
    head_mode: str = "cls",
    num_workers: int = 4,
    grad_accum_steps: int = 1,
    warmup_steps: int = 500,
    max_grad_norm: float = 1.0,
    use_bf16: bool = True,
) -> dict[str, Any]:
    det_cfg = configure_determinism(seed, strict=True)
    manifest_policy = validate_training_manifest(manifest_path, allow_deprecated=allow_deprecated_manifest)
    df = pd.read_parquet(manifest_path)
    bad_size_rows = None
    max_pixel_count = None
    if "pixel_count" in df.columns:
        bad_size_rows = int((df["pixel_count"].isna() | (df["pixel_count"] > 50_000_000)).sum())
        max_pixel_count = int(df["pixel_count"].max()) if len(df) else 0
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    cal_df = df[df["split"] == "calibration"].copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = build_processor(model_name, token=True)
    spec = inspect_backbone(model_name, token=True)
    pin_memory = device.type == "cuda"
    train_loader = build_dataloader(train_df, processor, batch_size=batch_size, shuffle=True, seed=seed, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = build_dataloader(val_df, processor, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers, pin_memory=pin_memory)
    cal_loader = build_dataloader(cal_df, processor, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers, pin_memory=pin_memory)

    model = Dinov3BinaryClassifier(model_name, token=True, head_mode=head_mode)
    model.freeze_backbone()
    model.to(device)

    optimizer = torch.optim.AdamW(build_adamw_param_groups(model.head, weight_decay), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    grad_accum_steps = max(1, int(grad_accum_steps))
    total_optimizer_steps = max(1, epochs * math.ceil(max(1, len(train_loader)) / grad_accum_steps))
    scheduler = build_warmup_cosine_scheduler(optimizer, total_optimizer_steps, warmup_steps)
    history: list[dict[str, Any]] = []
    best_val_sn34 = -1.0
    output_dir.mkdir(parents=True, exist_ok=True)
    best_head_path = output_dir / "frozen_probe_head.safetensors"
    mlflow_state = _maybe_start_mlflow(
        enable_mlflow,
        output_dir,
        {
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_hash(manifest_path),
            "model_name": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "head_mode": head_mode,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "grad_accum_steps": grad_accum_steps,
            "warmup_steps": warmup_steps,
            "max_grad_norm": max_grad_norm,
            "precision": "bf16" if use_bf16 and device.type == "cuda" else "fp32",
            "determinism": determinism_report(det_cfg),
            "manifest_policy_status": manifest_policy["status"],
            "allowed_use": manifest_policy["allowed_use"],
        },
    )

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            total_batches = 0
            grad_norms: list[float] = []
            skipped_steps = 0
            optimizer.zero_grad(set_to_none=True)
            for batch in train_loader:
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                    logits = model(pixel_values)
                    loss = ce_plus_brier_loss(logits, labels, brier_weight=0.25) / grad_accum_steps
                loss.backward()
                should_step = (total_batches + 1) % grad_accum_steps == 0 or (total_batches + 1) == len(train_loader)
                if should_step:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.head.parameters(), max_grad_norm)
                    grad_norm_value = float(grad_norm.detach().cpu()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
                    grad_norms.append(grad_norm_value)
                    if math.isfinite(grad_norm_value):
                        optimizer.step()
                        scheduler.step()
                    else:
                        skipped_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                total_loss += float(loss.item()) * grad_accum_steps
                total_batches += 1

            train_metrics, _ = evaluate(model, train_loader, device)
            val_metrics, val_records = evaluate(model, val_loader, device)
            cal_metrics, cal_records = evaluate(model, cal_loader, device)
            epoch_row = {
                "epoch": epoch,
                "train_loss": total_loss / max(1, total_batches),
                "lr": float(scheduler.get_last_lr()[0]),
                "grad_norm_pre_clip_mean": float(np.mean(grad_norms)) if grad_norms else None,
                "grad_skipped_steps": skipped_steps,
                "train": train_metrics,
                "val": val_metrics,
                "calibration": cal_metrics,
            }
            history.append(epoch_row)
            _mlflow_log_metrics(mlflow_state, "train", train_metrics | {"loss": epoch_row["train_loss"]}, epoch)
            _mlflow_log_metrics(mlflow_state, "val", val_metrics, epoch)
            _mlflow_log_metrics(mlflow_state, "calibration", cal_metrics, epoch)
            if val_metrics["sn34_score"] > best_val_sn34:
                best_val_sn34 = float(val_metrics["sn34_score"])
                save_head_safetensors(model, best_head_path)
                write_parquet(val_records, output_dir / "best_val_records.parquet")
                write_parquet(cal_records, output_dir / "best_calibration_records.parquet")
    except Exception:
        if mlflow_state is not None:
            mlflow_state[0].end_run(status="FAILED")
        raise

    report = {
        "status": "pass",
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash(manifest_path),
        "manifest_policy": manifest_policy,
        "bad_size_rows_over_50mp_or_missing": bad_size_rows,
        "max_pixel_count": max_pixel_count,
        "model_name": model_name,
        "device": str(device),
        "backbone_hidden_size": spec.hidden_size,
        "image_mean": spec.image_mean,
        "image_std": spec.image_std,
        "image_size": spec.image_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "head_mode": head_mode,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "grad_accum_steps": grad_accum_steps,
        "warmup_steps": warmup_steps,
        "max_grad_norm": max_grad_norm,
        "precision": "bf16" if use_bf16 and device.type == "cuda" else "fp32",
        "determinism": determinism_report(det_cfg),
        "best_val_sn34": best_val_sn34,
        "head_safetensors": str(best_head_path),
        "history": history,
    }
    write_json(output_dir / "train_report.json", report)
    _mlflow_end(mlflow_state, output_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train frozen DINOv3 probe on the active size-safe C.2 split.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_C2_SPLIT_MANIFEST)
    parser.add_argument("--model-name", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    parser.add_argument("--output-dir", type=Path, default=Path("sn34_discriminator/runs/experiments/frozen_probe_dinov3_b"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--head-mode", choices=HEAD_MODES, default="cls")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--enable-mlflow", action="store_true")
    parser.add_argument(
        "--allow-deprecated-manifest",
        action="store_true",
        help="Allow old Block B candidate split manifests for explicit reproduction only.",
    )
    args = parser.parse_args()
    report = train(
        args.manifest,
        args.model_name,
        args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        enable_mlflow=args.enable_mlflow,
        allow_deprecated_manifest=args.allow_deprecated_manifest,
        head_mode=args.head_mode,
        num_workers=args.num_workers,
        grad_accum_steps=args.grad_accum_steps,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        use_bf16=not args.no_bf16,
    )
    print(f"wrote {args.output_dir / 'train_report.json'} best_val_sn34={report['best_val_sn34']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
