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

from sn34disc.calibration.logit_calibrator import fit_calibrator
from sn34disc.data.common import manifest_hash, project_root, write_json, write_parquet
from sn34disc.data.hard_bucket_sampler import build_family_diverse_batch_sampler
from sn34disc.data.manifest_policy import DEFAULT_C2_SPLIT_MANIFEST, validate_training_manifest
from sn34disc.evaluation.metrics import compute_binary_metrics, logits_to_probs
from sn34disc.evaluation.resolution_sweep import ResizeStrategy, build_resolution_loader, collect_logits
from sn34disc.models.dinov3_binary import HEAD_MODES, TUNING_MODES, Dinov3BinaryClassifier, build_processor, inspect_backbone
from sn34disc.training.augmentations import AugLevel, HierarchicalAugmentConfig, apply_hierarchical_augmentation
from sn34disc.training.determinism import (
    configure_determinism,
    determinism_report,
    make_dataloader_generator,
    make_worker_init_fn,
)
from sn34disc.training.losses import loss_with_components, symmetric_kl_from_logits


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
    def __init__(
        self,
        df: pd.DataFrame,
        augment_config: HierarchicalAugmentConfig | None = None,
        dcpt_config: HierarchicalAugmentConfig | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.augment_config = augment_config
        self.dcpt_config = dcpt_config

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        clean_image = Image.open(row["local_path"]).convert("RGB")
        image = clean_image
        if self.augment_config is not None and self.augment_config.level != "off":
            image = apply_hierarchical_augmentation(image, self.augment_config, sample_seed=idx)
        dcpt_image = None
        if self.dcpt_config is not None and self.dcpt_config.level != "off":
            dcpt_image = apply_hierarchical_augmentation(clean_image, self.dcpt_config, sample_seed=idx + 1_000_003)
        return {
            "image": image,
            "dcpt_image": dcpt_image,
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
    batch_sampler: Any | None = None,
    augment_config: HierarchicalAugmentConfig | None = None,
    dcpt_config: HierarchicalAugmentConfig | None = None,
) -> DataLoader:
    dataset = ManifestImageDataset(df, augment_config=augment_config, dcpt_config=dcpt_config)

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        images = [item["image"] for item in items]
        enc = processor(images=images, return_tensors="pt")
        batch = {
            "pixel_values": enc["pixel_values"],
            "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
            "dataset_name": [item["dataset"] for item in items],
            "media_type": [item["media_type"] for item in items],
            "generator_model": [item["generator_model"] for item in items],
            "iso_week": [item["iso_week"] for item in items],
            "sample_id": [item["sample_id"] for item in items],
        }
        if any(item.get("dcpt_image") is not None for item in items):
            dcpt_images = [item["dcpt_image"] if item["dcpt_image"] is not None else item["image"] for item in items]
            dcpt_enc = processor(images=dcpt_images, return_tensors="pt")
            batch["dcpt_pixel_values"] = dcpt_enc["pixel_values"]
        return batch

    kwargs: dict[str, Any] = {
        "num_workers": int(num_workers),
        "collate_fn": collate,
        "worker_init_fn": make_worker_init_fn(seed),
        "pin_memory": bool(pin_memory),
    }
    if batch_sampler is None:
        kwargs["batch_size"] = batch_size
        kwargs["shuffle"] = shuffle
        kwargs["generator"] = make_dataloader_generator(seed)
    else:
        kwargs["batch_sampler"] = batch_sampler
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


def evaluate_locked_resolution(
    model: torch.nn.Module,
    processor: Any,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    device: torch.device,
    *,
    resolution: int,
    resize_strategy: ResizeStrategy,
    batch_size: int,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> dict[str, Any]:
    val_loader = build_resolution_loader(
        val_df,
        processor,
        resolution,
        resize_strategy,
        batch_size,
        seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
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

    val_logits, val_rows, val_ms = collect_logits(model, val_loader, device)
    cal_logits, cal_rows, cal_ms = collect_logits(model, cal_loader, device)
    val_labels = val_rows["label"].to_numpy(dtype=np.int64)
    cal_labels = cal_rows["label"].to_numpy(dtype=np.int64)

    calibrator, cal_report = fit_calibrator(cal_logits, cal_labels, use_bias=True)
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

    calibrated_val_records = val_rows.copy()
    calibrated_val_records["probs"] = [row.tolist() for row in logits_to_probs(calibrated_val_logits)]
    calibrated_val_records["predicted"] = calibrated_val_records["probs"].map(lambda row: int(np.argmax(row)))
    calibrated_val_records["correct"] = (
        calibrated_val_records["predicted"].to_numpy(dtype=np.int64)
        == calibrated_val_records["label"].to_numpy(dtype=np.int64)
    )

    calibrated_cal_records = cal_rows.copy()
    calibrated_cal_records["probs"] = [row.tolist() for row in logits_to_probs(calibrated_cal_logits)]
    calibrated_cal_records["predicted"] = calibrated_cal_records["probs"].map(lambda row: int(np.argmax(row)))
    calibrated_cal_records["correct"] = (
        calibrated_cal_records["predicted"].to_numpy(dtype=np.int64)
        == calibrated_cal_records["label"].to_numpy(dtype=np.int64)
    )

    return {
        "resolution": int(resolution),
        "resize_strategy": resize_strategy,
        "val_before": val_before,
        "val_after": val_after,
        "calibration_after": cal_after,
        "calibrator": {
            "status": cal_report["status"],
            "temperature": cal_report["temperature"],
            "bias": cal_report["bias"],
        },
        "val_inference_time_ms_per_image": float(val_ms),
        "calibration_inference_time_ms_per_image": float(cal_ms),
        "calibrated_val_records": calibrated_val_records,
        "calibrated_calibration_records": calibrated_cal_records,
    }


def save_head_safetensors(model: Dinov3BinaryClassifier, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.head.state_dict().items()}
    save_file(state, str(output))


def save_trainable_safetensors(model: Dinov3BinaryClassifier, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
        if name in trainable_names
    }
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
    loss_name: str = "ce_brier",
    brier_weight: float = 0.25,
    focal_weight: float = 1.0,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.5,
    label_smoothing: float = 0.05,
    sampler_name: str = "none",
    failures_parquet: Path | None = None,
    hard_family_cap: float = 0.25,
    hard_dataset_cap: float = 0.30,
    augmentation_level: AugLevel = "off",
    dcpt_level: AugLevel = "off",
    dcpt_kl_weight: float = 0.0,
    eval_resolution: int | None = None,
    eval_resize_strategy: ResizeStrategy = "squish",
    skip_train_eval: bool = False,
    tuning_mode: str = "frozen",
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
    if eval_resolution is not None and eval_resolution % 16 != 0:
        raise ValueError(f"eval_resolution must be a multiple of 16 for ViT/16: {eval_resolution}")
    pin_memory = device.type == "cuda"
    augment_config = HierarchicalAugmentConfig(level=augmentation_level, seed=seed)
    dcpt_config = HierarchicalAugmentConfig(level=dcpt_level, seed=seed + 17)
    sampler_summary: dict[str, Any] | None = None
    train_batch_sampler = None
    train_shuffle = True
    if sampler_name == "hard_bucket":
        train_batch_sampler, sampler_summary = build_family_diverse_batch_sampler(
            train_df,
            batch_size=batch_size,
            seed=seed,
            failures_parquet=failures_parquet,
            family_cap_fraction=hard_family_cap,
            dataset_cap_fraction=hard_dataset_cap,
        )
        train_shuffle = False
    elif sampler_name != "none":
        raise ValueError(f"sampler_name must be 'none' or 'hard_bucket', got {sampler_name!r}")
    train_loader = build_dataloader(
        train_df,
        processor,
        batch_size=batch_size,
        shuffle=train_shuffle,
        seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
        batch_sampler=train_batch_sampler,
        augment_config=augment_config,
        dcpt_config=dcpt_config,
    )
    val_loader = build_dataloader(val_df, processor, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers, pin_memory=pin_memory)
    cal_loader = build_dataloader(cal_df, processor, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers, pin_memory=pin_memory)

    if tuning_mode not in TUNING_MODES:
        raise ValueError(f"tuning_mode must be one of {TUNING_MODES}, got {tuning_mode!r}")
    model = Dinov3BinaryClassifier(
        model_name,
        token=True,
        head_mode=head_mode,
        l2_normalize_features=tuning_mode in {"layernorm", "frozen_with_metric_head"},
    )
    trainable_report = model.configure_tuning_mode(tuning_mode)
    model.to(device)

    optimizer = torch.optim.AdamW(build_adamw_param_groups(model, weight_decay), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    grad_accum_steps = max(1, int(grad_accum_steps))
    total_optimizer_steps = max(1, epochs * math.ceil(max(1, len(train_loader)) / grad_accum_steps))
    scheduler = build_warmup_cosine_scheduler(optimizer, total_optimizer_steps, warmup_steps)
    history: list[dict[str, Any]] = []
    best_val_sn34 = -1.0
    best_metric_name = "val_sn34_score"
    output_dir.mkdir(parents=True, exist_ok=True)
    best_head_path = output_dir / "frozen_probe_head.safetensors"
    best_trainable_path = output_dir / "trainable_params.safetensors"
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
            "tuning_mode": tuning_mode,
            "trainable_parameters": trainable_report,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "grad_accum_steps": grad_accum_steps,
            "warmup_steps": warmup_steps,
            "max_grad_norm": max_grad_norm,
            "precision": "bf16" if use_bf16 and device.type == "cuda" else "fp32",
            "loss_name": loss_name,
            "brier_weight": brier_weight,
            "focal_weight": focal_weight,
            "focal_gamma": focal_gamma,
            "focal_alpha": focal_alpha,
            "label_smoothing": label_smoothing,
            "sampler_name": sampler_name,
            "sampler_summary": sampler_summary,
            "augmentation": augment_config.to_dict(),
            "dcpt": {
                "level": dcpt_level,
                "kl_weight": float(dcpt_kl_weight),
            },
            "locked_eval_config": {
                "resolution": eval_resolution,
                "resize_strategy": eval_resize_strategy if eval_resolution is not None else None,
            },
            "skip_train_eval": skip_train_eval,
            "determinism": determinism_report(det_cfg),
            "manifest_policy_status": manifest_policy["status"],
            "allowed_use": manifest_policy["allowed_use"],
        },
    )

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            loss_component_totals: dict[str, float] = {}
            total_batches = 0
            grad_norms: list[float] = []
            skipped_steps = 0
            optimizer.zero_grad(set_to_none=True)
            for batch in train_loader:
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                    logits = model(pixel_values)
                    loss_unscaled, loss_parts = loss_with_components(
                        logits,
                        labels,
                        loss_name=loss_name,
                        brier_weight=brier_weight,
                        focal_weight=focal_weight,
                        focal_gamma=focal_gamma,
                        focal_alpha=focal_alpha,
                        label_smoothing=label_smoothing,
                    )
                    if dcpt_kl_weight > 0.0 and "dcpt_pixel_values" in batch:
                        dcpt_pixel_values = batch["dcpt_pixel_values"].to(device)
                        dcpt_logits = model(dcpt_pixel_values)
                        dcpt_supervised_loss, dcpt_supervised_parts = loss_with_components(
                            dcpt_logits,
                            labels,
                            loss_name=loss_name,
                            brier_weight=brier_weight,
                            focal_weight=focal_weight,
                            focal_gamma=focal_gamma,
                            focal_alpha=focal_alpha,
                            label_smoothing=label_smoothing,
                        )
                        dcpt_kl = symmetric_kl_from_logits(logits, dcpt_logits)
                        loss_unscaled = 0.5 * (loss_unscaled + dcpt_supervised_loss) + float(dcpt_kl_weight) * dcpt_kl
                        loss_parts["loss_total"] = float(loss_unscaled.detach().cpu())
                        loss_parts["loss_dcpt_supervised"] = float(dcpt_supervised_loss.detach().cpu())
                        loss_parts["loss_dcpt_kl"] = float(dcpt_kl.detach().cpu())
                        loss_parts["dcpt_kl_weight"] = float(dcpt_kl_weight)
                        if dcpt_supervised_parts.get("loss_brier") is not None:
                            loss_parts["loss_dcpt_brier"] = float(dcpt_supervised_parts["loss_brier"])
                    loss = loss_unscaled / grad_accum_steps
                loss.backward()
                should_step = (total_batches + 1) % grad_accum_steps == 0 or (total_batches + 1) == len(train_loader)
                if should_step:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_grad_norm)
                    grad_norm_value = float(grad_norm.detach().cpu()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
                    grad_norms.append(grad_norm_value)
                    if math.isfinite(grad_norm_value):
                        optimizer.step()
                        scheduler.step()
                    else:
                        skipped_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                total_loss += float(loss.item()) * grad_accum_steps
                for key, value in loss_parts.items():
                    if isinstance(value, (int, float)) and value == value:
                        loss_component_totals[key] = loss_component_totals.get(key, 0.0) + float(value)
                total_batches += 1

            if skip_train_eval:
                train_metrics = {}
            else:
                train_metrics, _ = evaluate(model, train_loader, device)
            val_metrics, val_records = evaluate(model, val_loader, device)
            cal_metrics, cal_records = evaluate(model, cal_loader, device)
            locked_eval = None
            metric_to_lock = float(val_metrics["sn34_score"])
            if eval_resolution is not None:
                locked_eval = evaluate_locked_resolution(
                    model,
                    processor,
                    val_df,
                    cal_df,
                    device,
                    resolution=eval_resolution,
                    resize_strategy=eval_resize_strategy,
                    batch_size=batch_size,
                    seed=seed,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                )
                metric_to_lock = float(locked_eval["val_after"]["sn34_score"])
                best_metric_name = "locked_eval_calibrated_sn34"
            epoch_row = {
                "epoch": epoch,
                "train_loss": total_loss / max(1, total_batches),
                "loss_components": {key: value / max(1, total_batches) for key, value in loss_component_totals.items()},
                "lr": float(scheduler.get_last_lr()[0]),
                "grad_norm_pre_clip_mean": float(np.mean(grad_norms)) if grad_norms else None,
                "grad_skipped_steps": skipped_steps,
                "train": train_metrics,
                "val": val_metrics,
                "calibration": cal_metrics,
            }
            if locked_eval is not None:
                epoch_row["locked_eval"] = {
                    "resolution": locked_eval["resolution"],
                    "resize_strategy": locked_eval["resize_strategy"],
                    "val_before": locked_eval["val_before"],
                    "val_after": locked_eval["val_after"],
                    "calibration_after": locked_eval["calibration_after"],
                    "calibrator": locked_eval["calibrator"],
                    "val_inference_time_ms_per_image": locked_eval["val_inference_time_ms_per_image"],
                    "calibration_inference_time_ms_per_image": locked_eval["calibration_inference_time_ms_per_image"],
                }
            history.append(epoch_row)
            _mlflow_log_metrics(mlflow_state, "train", train_metrics | {"loss": epoch_row["train_loss"]}, epoch)
            _mlflow_log_metrics(mlflow_state, "val", val_metrics, epoch)
            _mlflow_log_metrics(mlflow_state, "calibration", cal_metrics, epoch)
            if locked_eval is not None:
                _mlflow_log_metrics(mlflow_state, "locked_eval_val", locked_eval["val_after"], epoch)
                _mlflow_log_metrics(mlflow_state, "locked_eval_calibration", locked_eval["calibration_after"], epoch)
            if metric_to_lock > best_val_sn34:
                best_val_sn34 = metric_to_lock
                save_head_safetensors(model, best_head_path)
                save_trainable_safetensors(model, best_trainable_path)
                if locked_eval is not None:
                    write_parquet(locked_eval["calibrated_val_records"], output_dir / "best_val_records.parquet")
                    write_parquet(locked_eval["calibrated_calibration_records"], output_dir / "best_calibration_records.parquet")
                else:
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
        "tuning_mode": tuning_mode,
        "trainable_parameters": trainable_report,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "grad_accum_steps": grad_accum_steps,
        "warmup_steps": warmup_steps,
        "max_grad_norm": max_grad_norm,
        "precision": "bf16" if use_bf16 and device.type == "cuda" else "fp32",
        "loss_name": loss_name,
        "brier_weight": brier_weight,
        "focal_weight": focal_weight,
        "focal_gamma": focal_gamma,
        "focal_alpha": focal_alpha,
        "label_smoothing": label_smoothing,
        "sampler_name": sampler_name,
        "sampler_summary": sampler_summary,
        "augmentation": augment_config.to_dict(),
        "dcpt": {
            "level": dcpt_level,
            "kl_weight": float(dcpt_kl_weight),
            "enabled": bool(dcpt_kl_weight > 0.0 and dcpt_level != "off"),
        },
        "locked_eval_config": {
            "resolution": eval_resolution,
            "resize_strategy": eval_resize_strategy if eval_resolution is not None else None,
        },
        "skip_train_eval": skip_train_eval,
        "determinism": determinism_report(det_cfg),
        "best_val_sn34": best_val_sn34,
        "best_metric_name": best_metric_name,
        "head_safetensors": str(best_head_path),
        "trainable_safetensors": str(best_trainable_path),
        "history": history,
    }
    write_json(output_dir / "train_report.json", report)
    _mlflow_end(mlflow_state, output_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train frozen DINOv3 probe on the active size-safe C.2 split.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_C2_SPLIT_MANIFEST)
    parser.add_argument("--model-name", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    parser.add_argument("--output-dir", type=Path, default=project_root() / "runs/experiments/frozen_probe_dinov3_b")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--head-mode", choices=HEAD_MODES, default="cls")
    parser.add_argument("--tuning-mode", choices=TUNING_MODES, default="frozen")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--loss", choices=("ce_brier", "forensic"), default="ce_brier")
    parser.add_argument("--brier-weight", type=float, default=0.25)
    parser.add_argument("--focal-weight", type=float, default=1.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--sampler", choices=("none", "hard_bucket"), default="none")
    parser.add_argument("--failures-parquet", type=Path)
    parser.add_argument("--hard-family-cap", type=float, default=0.25)
    parser.add_argument("--hard-dataset-cap", type=float, default=0.30)
    parser.add_argument("--augmentation-level", choices=("off", "l1", "l2", "l3", "l4", "mixed"), default="off")
    parser.add_argument("--dcpt-level", choices=("off", "l1", "l2", "l3", "l4", "mixed"), default="off")
    parser.add_argument("--dcpt-kl-weight", type=float, default=0.0)
    parser.add_argument("--eval-resolution", type=int, default=None)
    parser.add_argument(
        "--eval-resize-strategy",
        choices=("center_crop", "squish", "letterbox", "random_resized_crop"),
        default="squish",
    )
    parser.add_argument("--skip-train-eval", action="store_true")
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
        tuning_mode=args.tuning_mode,
        num_workers=args.num_workers,
        grad_accum_steps=args.grad_accum_steps,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        use_bf16=not args.no_bf16,
        loss_name=args.loss,
        brier_weight=args.brier_weight,
        focal_weight=args.focal_weight,
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha,
        label_smoothing=args.label_smoothing,
        sampler_name=args.sampler,
        failures_parquet=args.failures_parquet,
        hard_family_cap=args.hard_family_cap,
        hard_dataset_cap=args.hard_dataset_cap,
        augmentation_level=args.augmentation_level,
        dcpt_level=args.dcpt_level,
        dcpt_kl_weight=args.dcpt_kl_weight,
        eval_resolution=args.eval_resolution,
        eval_resize_strategy=args.eval_resize_strategy,
        skip_train_eval=args.skip_train_eval,
    )
    print(f"wrote {args.output_dir / 'train_report.json'} best_val_sn34={report['best_val_sn34']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
