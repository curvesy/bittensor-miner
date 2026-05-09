"""F.2 DINOv3-L RSLoRA fine-tuning with pairwise LPT loss.

Key techniques (2026 NTIRE / ICLR / NeurIPS winner configs):
  - RSLoRA r=32 alpha=64 use_rslora=True — all attn + FFN projections
  - True ShallowReal MAC head: CLS + each register token + mean(patches)
    -> 512 -> GELU -> Dropout -> 2  (concat dim = 6*hidden for DINOv3-L's 4 regs)
  - LPT pairwise loss: CE(clean)+CE(dist)+0.5*KL+0.25*MSE(feat)+0.25*Brier
  - AuxFFN (--use-auxffn): pre-LN inverted-bottleneck feature corrector applied
    to distorted-branch hidden states; training-only, never exported.
  - PPL (--use-ppl, ICLR 2026 arXiv 2504.01396): Random Patch Replacement
    (cross-batch swap variant) + patch-wise contrastive loss.
  - SCL (--use-scl, Khosla 2020): supervised contrastive on pooled MAC features
    using clean+distorted as the two augmented views; weight 0.05.
  - Pairwise AUC ranking (--use-auc-loss, LOGER 2026): low-weight 0.03 logistic
    pairwise BCE on the fake-ness margin.
  - Dynamic training resolution: random.choice([288, 384, 448]) per batch
  - Distortions: full LPT/PMM chain with Gaussian severity sampler (level=lpt)
  - Stochastic depth: --drop-path 0.1 (set on cfg.drop_path_rate + post-hoc enforced)
  - Deep supervision: 4 aux MAC heads on hidden_states[-5..-2], weight 0.3
    (primary head still uses last_hidden_state); set via --deep-sup
  - Sampler caps: family + dataset + GAS-Station ISO-week (--gas-week-cap-fraction)
  - Checkpoint race: raw best, EMA (decay 0.999), BEMA (NeurIPS 2025
    arXiv 2508.00180), SWA (uniform), and best_calibrated_lora (cal/held-out
    split, fresh T+bias+alpha each epoch).
  - Gradient checkpointing (always on CUDA, saves ~60% VRAM)
  - TF32 enabled (10-30% faster on Ampere+)
  - MLflow logging, safetensors checkpointing
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset

from sn34disc.data.common import manifest_hash, project_root, write_json, write_parquet
from sn34disc.data.hard_bucket_sampler import build_family_diverse_batch_sampler
from sn34disc.data.manifest_policy import DEFAULT_C2_SPLIT_MANIFEST, validate_training_manifest
from sn34disc.evaluation.metrics import compute_binary_metrics, logits_to_probs
from sn34disc.training.augmentations import AugLevel, HierarchicalAugmentConfig, apply_hierarchical_augmentation
from sn34disc.training.bema import BEMATracker, SWATracker
from sn34disc.training.losses import pairwise_auc_loss
from sn34disc.training.ppl import (
    PPL_VARIANT,
    PatchProjector,
    patch_contrastive_loss,
    random_patch_replace,
    split_patch_tokens,
)
from sn34disc.training.supcon import SupConProjector, supcon_loss
from sn34disc.training.determinism import (
    configure_determinism,
    determinism_report,
    make_dataloader_generator,
    make_worker_init_fn,
)

TRAIN_RESOLUTIONS = [288, 384, 448]
EVAL_RESOLUTION = 384
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DINO_L_MODEL_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_LORA_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "query",
    "key",
    "value",
    "dense",
    "fc1",
    "fc2",
    "wi",
    "wo",
)


# ── MAC head ──────────────────────────────────────────────────────────────────

class MACHead(nn.Module):
    """ShallowReal MAC head (NTIRE 2026 / arXiv 2505.05892).

    Concatenates [CLS, REG_0, ..., REG_{N-1}, mean(patches)] before the MLP.
    For DINOv3-L (4 registers) the feature dim is 6 * hidden_size = 6144.
    Concatenating individual registers (not their mean) preserves the decoupled
    local/global information they encode and was shown to give stronger linear
    classifier features than register-mean pooling.
    """

    def __init__(self, hidden_size: int, n_registers: int = 0, dropout: float = 0.15):
        super().__init__()
        self.n_registers = int(n_registers)
        n_parts = 1 + self.n_registers + 1  # CLS + each REG + patch-mean
        self.mlp = nn.Sequential(
            nn.Linear(n_parts * hidden_size, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 2),
        )

    def forward(self, last_hidden_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls = last_hidden_state[:, 0]
        patches = last_hidden_state[:, 1 + self.n_registers :]
        parts: list[torch.Tensor] = [cls]
        for i in range(self.n_registers):
            parts.append(last_hidden_state[:, 1 + i])
        parts.append(patches.mean(1))
        feat = torch.cat(parts, dim=-1).float()
        return feat, self.mlp(feat)


def resolve_lora_target_modules(
    model: nn.Module,
    requested: list[str] | None = None,
) -> list[str]:
    """Resolve LoRA target module suffixes against the loaded backbone.

    Transformers/PEFT releases have changed DINO-family projection names
    (`query/key/value/dense` vs `q_proj/k_proj/v_proj/o_proj` etc.). PEFT
    expects target suffixes that actually exist in the current model; otherwise
    the rental fails before training. This resolver keeps explicit user targets
    strict, but auto-discovers the default projection suffixes.
    """
    linear_suffixes = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    }
    if requested:
        missing = sorted(set(requested) - linear_suffixes)
        if missing:
            sample = ", ".join(sorted(linear_suffixes)[:40])
            raise ValueError(
                f"Requested LoRA target module(s) not found: {missing}. "
                f"Available Linear suffixes include: {sample}"
            )
        return sorted(dict.fromkeys(requested))

    targets = [suffix for suffix in DINO_LORA_TARGET_SUFFIXES if suffix in linear_suffixes]
    if not targets:
        sample = ", ".join(sorted(linear_suffixes)[:40])
        raise ValueError(
            "Could not auto-resolve LoRA targets for this backbone. "
            f"Available Linear suffixes include: {sample}"
        )
    return targets


# ── AuxFFN: LPT inverted-bottleneck feature corrector ─────────────────────────

class AuxFFN(nn.Module):
    """Pre-LN inverted-bottleneck FFN with residual, applied to distorted-branch
    last_hidden_state during training only.

    Standard transformer FFN block (LayerNorm → Linear(D→4D) → GELU → Dropout →
    Linear(4D→D)) with residual connection. The role is to "correct" features
    extracted from the distorted view so the LPT feature-MSE loss against the
    clean features becomes a meaningful learning signal instead of merely
    encouraging the backbone to ignore distortions.

    Training-only — never serialized into the submitted package.
    """

    def __init__(self, hidden_size: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, expansion * hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * hidden_size, hidden_size),
        )
        # Initialize last linear to zero so the residual starts as identity.
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.ffn(self.norm(hidden))


# ── LPT pairwise loss ─────────────────────────────────────────────────────────

def lpt_loss(
    logits_c: torch.Tensor,
    logits_d: torch.Tensor,
    feat_c: torch.Tensor,
    feat_d: torch.Tensor,
    labels: torch.Tensor,
    kl_weight: float = 0.5,
    mse_weight: float = 0.25,
    brier_weight: float = 0.25,
    label_smoothing: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """TeleAI LPT loss (arXiv 2604.12307): CE(clean) + CE(dist) + KL + MSE(feat) + Brier."""
    ce_c = F.cross_entropy(logits_c, labels, label_smoothing=label_smoothing)
    ce_d = F.cross_entropy(logits_d, labels, label_smoothing=label_smoothing)
    log_p_c = F.log_softmax(logits_c, dim=-1)
    log_p_d = F.log_softmax(logits_d, dim=-1)
    kl = F.kl_div(log_p_d, log_p_c.exp().detach(), reduction="batchmean")
    feat_mse = F.mse_loss(feat_d, feat_c.detach())
    p_fake = log_p_c.exp()[:, 1]
    brier = ((p_fake - labels.float()) ** 2).mean()
    total = ce_c + ce_d + kl_weight * kl + mse_weight * feat_mse + brier_weight * brier
    return total, {
        "ce_c": ce_c.item(),
        "ce_d": ce_d.item(),
        "kl": kl.item(),
        "mse": feat_mse.item(),
        "brier": brier.item(),
        "total": total.item(),
    }


# ── Dataset + dataloader ──────────────────────────────────────────────────────

class LoraDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        augment_config: HierarchicalAugmentConfig | None = None,
        dcpt_config: HierarchicalAugmentConfig | None = None,
        path_roots: list[Path] | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.augment_config = augment_config
        self.dcpt_config = dcpt_config
        self.path_roots = path_roots or default_image_path_roots()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        clean = Image.open(resolve_image_path(str(row["local_path"]), self.path_roots)).convert("RGB")
        image = clean
        if self.augment_config is not None and self.augment_config.level != "off":
            image = apply_hierarchical_augmentation(image, self.augment_config, sample_seed=idx)
        dcpt = None
        if self.dcpt_config is not None and self.dcpt_config.level != "off":
            dcpt = apply_hierarchical_augmentation(clean, self.dcpt_config, sample_seed=idx + 1_000_003)
        return {
            "image": image,
            "dcpt_image": dcpt,
            "label": int(row["label"]),
            "dataset": str(row["dataset"]),
            "media_type": str(row["media_type"]),
            "sample_id": str(row["sample_id"]),
        }


def default_image_path_roots() -> list[Path]:
    """Candidate roots for rental/local manifest path remapping.

    Resolution order (first existing match wins):
      1. ``$SN34_DATA_ROOT`` and ``$SN34_DATA_ROOT/gasbench_cache``
      2. ``$GASBENCH_CACHE`` / ``$SN34_GASBENCH_CACHE``
      3. ``$DATA_DIR/gasbench_cache``
      4. CWD, project root, project root parent
      5. project_root/.local_data/sn34/gasbench_cache (laptop default)
      6. ``$HOME/sn34_data/gasbench_cache`` (rent_box_setup.sh fallback)

    ``SN34_DATA_ROOT`` is the 2026 single-source-of-truth env var: set it on the
    rental box and every component (trainer, sweep, exporter, verifier) finds
    the cache without further config.
    """
    root = project_root()
    roots: list[Path] = []
    sn34_data_root = os.environ.get("SN34_DATA_ROOT")
    if sn34_data_root:
        roots.append(Path(sn34_data_root))
        roots.append(Path(sn34_data_root) / "gasbench_cache")
    for env_name in ("GASBENCH_CACHE", "SN34_GASBENCH_CACHE"):
        value = os.environ.get(env_name)
        if value:
            roots.append(Path(value))
    data_dir = os.environ.get("DATA_DIR")
    if data_dir:
        roots.append(Path(data_dir) / "gasbench_cache")
    roots.extend([
        Path.cwd(),
        root,
        root.parent,
        root / ".local_data" / "sn34" / "gasbench_cache",
    ])
    # rent_box_setup.sh defaults to this when /data is not writable.
    roots.append(Path.home() / "sn34_data" / "gasbench_cache")
    deduped: list[Path] = []
    seen: set[str] = set()
    for root_candidate in roots:
        key = str(root_candidate)
        if key not in seen:
            deduped.append(root_candidate)
            seen.add(key)
    return deduped


def resolve_image_path(value: str, roots: list[Path] | None = None) -> Path:
    path = Path(value)
    if path.exists():
        return path
    roots = roots or default_image_path_roots()
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend(root / path for root in roots)

    marker = ".local_data/sn34/gasbench_cache/"
    if marker in value:
        suffix = value.split(marker, 1)[1]
        candidates.extend(root / suffix for root in roots)

    marker = "gasbench_cache/"
    if marker in value:
        suffix = value.split(marker, 1)[1]
        candidates.extend(root / suffix for root in roots)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"image not found: {value}. Tried {len(candidates)} candidate path(s). "
        "Sync the gasbench image cache to this rental box or rebuild the manifest "
        "with rental-local paths."
    )


def assert_manifest_paths_exist(df: pd.DataFrame, *, sample_size: int = 512) -> dict[str, Any]:
    if "local_path" not in df.columns:
        raise ValueError("manifest must contain local_path")
    sample = df["local_path"].dropna().astype(str).head(sample_size).tolist()
    missing: list[str] = []
    roots = default_image_path_roots()
    for value in sample:
        try:
            resolve_image_path(value, roots)
        except FileNotFoundError:
            missing.append(value)
            if len(missing) >= 10:
                break
    if missing:
        roots_text = "\n  - ".join(str(root) for root in roots)
        raise FileNotFoundError(
            "manifest image files are missing on this machine. First missing paths:\n  - "
            + "\n  - ".join(missing)
            + "\nCandidate roots checked:\n  - "
            + roots_text
            + "\nFix: rsync the gasbench_cache directory or rebuild B.2.9 on this rental box."
        )
    return {"checked": len(sample), "path_roots": [str(root) for root in roots]}


def _preprocess(img: Image.Image, res: int) -> torch.Tensor:
    img = img.resize((res, res), Image.BICUBIC)
    t = TF.to_tensor(img)
    return TF.normalize(t, mean=IMAGENET_MEAN, std=IMAGENET_STD)


def _make_collate(train_mode: bool) -> Any:
    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        res = random.choice(TRAIN_RESOLUTIONS) if train_mode else EVAL_RESOLUTION
        pixel_values = torch.stack([_preprocess(item["image"], res) for item in items])
        batch: dict[str, Any] = {
            "pixel_values": pixel_values,
            "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
            "dataset_name": [item["dataset"] for item in items],
            "media_type": [item["media_type"] for item in items],
            "sample_id": [item["sample_id"] for item in items],
            "resolution": res,
        }
        if any(item.get("dcpt_image") is not None for item in items):
            batch["dcpt_pixel_values"] = torch.stack([
                _preprocess(item["dcpt_image"] if item["dcpt_image"] is not None else item["image"], res)
                for item in items
            ])
        return batch
    return collate


def build_lora_dataloader(
    df: pd.DataFrame,
    batch_size: int,
    shuffle: bool,
    train_mode: bool,
    seed: int = 34,
    num_workers: int = 4,
    pin_memory: bool = True,
    augment_config: HierarchicalAugmentConfig | None = None,
    dcpt_config: HierarchicalAugmentConfig | None = None,
    batch_sampler: Any | None = None,
) -> DataLoader:
    dataset = LoraDataset(df, augment_config=augment_config, dcpt_config=dcpt_config)
    kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "collate_fn": _make_collate(train_mode),
        "worker_init_fn": make_worker_init_fn(seed),
        "pin_memory": pin_memory,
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


# ── Optimizer + scheduler ─────────────────────────────────────────────────────

def build_adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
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


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_lora(
    backbone: nn.Module,
    head: MACHead,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame]:
    backbone.eval()
    head.eval()
    rows: list[dict[str, Any]] = []
    all_logits: list[np.ndarray] = []
    for batch in loader:
        out = backbone(pixel_values=batch["pixel_values"].to(device))
        _, logits = head(out.last_hidden_state)
        logits_np = logits.float().cpu().numpy()
        probs = (torch.softmax(logits, dim=1) if logits.dtype == torch.float32 else torch.softmax(logits.float(), dim=1)).cpu().numpy()
        labels = batch["labels"].cpu().numpy()
        all_logits.append(logits_np)
        for i in range(len(labels)):
            rows.append({
                "label": int(labels[i]),
                "predicted": int(probs[i].argmax()),
                "probs": probs[i].tolist(),
                "logits": logits_np[i].tolist(),
                "correct": bool(probs[i].argmax() == labels[i]),
                "dataset_name": batch["dataset_name"][i],
                "media_type": batch["media_type"][i],
                "sample_id": batch["sample_id"][i],
            })
    df = pd.DataFrame(rows)
    metrics = compute_binary_metrics(
        df["label"].to_numpy(dtype=np.int64),
        np.vstack(df["probs"].map(np.asarray).to_numpy()),
        df["media_type"].astype(str).to_numpy(),
    ).to_dict()
    return metrics, df


def _stratified_split_indices(labels: np.ndarray, frac_cal: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-class deterministic stratified split — duplicated from sweep_resolutions to
    avoid an evaluation->training import cycle."""
    rng = np.random.default_rng(seed)
    cal_parts: list[np.ndarray] = []
    held_parts: list[np.ndarray] = []
    for cls in sorted(np.unique(labels).tolist()):
        cls_idx = np.nonzero(labels == cls)[0]
        rng.shuffle(cls_idx)
        n_cal = int(round(len(cls_idx) * float(frac_cal)))
        n_cal = max(1, min(len(cls_idx) - 1, n_cal))
        cal_parts.append(cls_idx[:n_cal])
        held_parts.append(cls_idx[n_cal:])
    return np.sort(np.concatenate(cal_parts)), np.sort(np.concatenate(held_parts))


def _calibrated_holdout_metrics(
    eval_df: pd.DataFrame,
    cal_idx: np.ndarray,
    held_idx: np.ndarray,
) -> dict[str, Any]:
    """Fit T+bias+alpha on cal slice, return calibrated SN34/Brier/etc on held slice + calibrator params."""
    from sn34disc.calibration.logit_calibrator import fit_calibrator
    from sn34disc.calibration.logit_shift_alpha import fit_alpha

    logits = np.vstack(eval_df["logits"].map(np.asarray).to_numpy()).astype(np.float32)
    labels = eval_df["label"].to_numpy(dtype=np.int64)
    media = eval_df["media_type"].astype(str).to_numpy()

    cal_logits, cal_labels = logits[cal_idx], labels[cal_idx]
    held_logits, held_labels, held_media = logits[held_idx], labels[held_idx], media[held_idx]

    calibrator, cal_report = fit_calibrator(cal_logits, cal_labels, use_bias=True)
    if cal_report.get("status", "") == "skipped_insufficient_class_coverage":
        held_after = held_logits
        cal_after = cal_logits
    else:
        with torch.no_grad():
            held_after = calibrator(torch.from_numpy(held_logits).float()).cpu().numpy()
            cal_after = calibrator(torch.from_numpy(cal_logits).float()).cpu().numpy()
    alpha, _alpha_report = fit_alpha(cal_after, cal_labels)
    alpha = float(alpha)
    shifted = held_after.copy()
    shifted[:, 0] -= alpha
    shifted[:, 1] += alpha
    final = compute_binary_metrics(held_labels, logits_to_probs(shifted), held_media).to_dict()
    return {
        "metrics": {k: float(v) if isinstance(v, (int, float)) else v for k, v in final.items()},
        "calibrator": {
            "temperature": float(cal_report.get("temperature", 1.0)),
            "bias": [float(v) for v in cal_report.get("bias", [0.0, 0.0])],
            "alpha": alpha,
        },
        "n_cal": int(len(cal_labels)),
        "n_held": int(len(held_labels)),
    }


# ── DropPath / stochastic depth enforcement ───────────────────────────────────

def _enforce_drop_path(model: nn.Module, rate: float) -> int:
    """Walk the model and set drop_prob on any DropPath / StochasticDepth modules.

    Robust across HF/timm naming conventions. Returns the number of layers
    where the rate was applied. Linear depth-decay is the timm convention but
    a flat rate is simpler and works well for short PEFT runs.
    """
    n_set = 0
    for _name, module in model.named_modules():
        cls_name = module.__class__.__name__
        if cls_name in ("DropPath", "StochasticDepth", "Dinov3DropPath", "Dinov2DropPath"):
            if hasattr(module, "drop_prob"):
                module.drop_prob = float(rate)
                n_set += 1
            elif hasattr(module, "p"):
                module.p = float(rate)
                n_set += 1
    return n_set


# ── Checkpoint save ───────────────────────────────────────────────────────────

def save_lora_checkpoint(backbone: nn.Module, head: MACHead, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, torch.Tensor] = {}
    for name, param in backbone.named_parameters():
        if param.requires_grad:
            state[f"backbone.{name}"] = param.detach().cpu().contiguous()
    for name, param in head.named_parameters():
        state[f"head.{name}"] = param.detach().cpu().contiguous()
    save_file(state, str(path))


RESUME_STATE_FILENAME = "resume_state.pt"


def _module_cpu_state(module: nn.Module | None) -> dict[str, torch.Tensor] | None:
    if module is None:
        return None
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def _trainable_named_param_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in module.named_parameters()
        if param.requires_grad
    }


def _load_trainable_named_param_state(module: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(module.named_parameters())
    missing = sorted(set(state) - set(params))
    if missing:
        raise ValueError(f"resume contains unknown trainable parameter(s): {missing[:10]}")
    for name, value in state.items():
        params[name].data.copy_(value.to(device=params[name].device, dtype=params[name].dtype))


def _module_list_cpu_state(modules: list[nn.Module]) -> list[dict[str, torch.Tensor]]:
    return [{k: v.detach().cpu() for k, v in module.state_dict().items()} for module in modules]


def _to_cpu_state(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _to_cpu_state(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_cpu_state(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu_state(v) for v in value)
    return value


def _move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_resume_state(
    path: Path,
    *,
    epoch: int,
    manifest_path: Path,
    manifest_sha256: str,
    backbone: nn.Module,
    head: nn.Module,
    aux_heads: list[nn.Module],
    aux_ffn: nn.Module | None,
    patch_projector: nn.Module | None,
    scl_projector: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    history: list[dict[str, Any]],
    best_val_sn34: float,
    best_cal_sn34: float,
    best_calibrated_calibrator: dict[str, Any],
    ema_state: dict[str, torch.Tensor],
    ema_n: int,
    bema_tracker: BEMATracker | None,
    swa_tracker: SWATracker | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "format_version": 1,
        "epoch_completed": int(epoch),
        "manifest_path": str(manifest_path),
        "manifest_sha256": str(manifest_sha256),
        "backbone_trainable": _trainable_named_param_state(backbone),
        "head": _module_cpu_state(head),
        "aux_heads": _module_list_cpu_state(aux_heads),
        "aux_ffn": _module_cpu_state(aux_ffn),
        "patch_projector": _module_cpu_state(patch_projector),
        "scl_projector": _module_cpu_state(scl_projector),
        "optimizer": _to_cpu_state(optimizer.state_dict()),
        "scheduler": scheduler.state_dict(),
        "history": history,
        "best_val_sn34": float(best_val_sn34),
        "best_cal_sn34": float(best_cal_sn34),
        "best_calibrated_calibrator": best_calibrated_calibrator,
        "ema_state": _to_cpu_state(ema_state),
        "ema_n": int(ema_n),
        "bema_tracker": None if bema_tracker is None else bema_tracker.state_dict(),
        "swa_tracker": None if swa_tracker is None else swa_tracker.state_dict(),
        "rng": _rng_state(),
        "saved_at_unix": time.time(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_resume_state(
    path: Path,
    *,
    device: torch.device,
    backbone: nn.Module,
    head: nn.Module,
    aux_heads: list[nn.Module],
    aux_ffn: nn.Module | None,
    patch_projector: nn.Module | None,
    scl_projector: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    bema_tracker: BEMATracker | None,
    swa_tracker: SWATracker | None,
) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    _load_trainable_named_param_state(backbone, state["backbone_trainable"])
    head.load_state_dict(state["head"], strict=True)
    aux_states = state.get("aux_heads", [])
    if len(aux_states) != len(aux_heads):
        raise ValueError(f"resume aux_heads mismatch: state={len(aux_states)} current={len(aux_heads)}")
    for module, module_state in zip(aux_heads, aux_states, strict=True):
        module.load_state_dict(module_state, strict=True)
    if aux_ffn is not None and state.get("aux_ffn") is not None:
        aux_ffn.load_state_dict(state["aux_ffn"], strict=True)
    if patch_projector is not None and state.get("patch_projector") is not None:
        patch_projector.load_state_dict(state["patch_projector"], strict=True)
    if scl_projector is not None and state.get("scl_projector") is not None:
        scl_projector.load_state_dict(state["scl_projector"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    _move_optimizer_state_to_device(optimizer, device)
    scheduler.load_state_dict(state["scheduler"])
    if bema_tracker is not None and state.get("bema_tracker") is not None:
        bema_tracker.load_state_dict(state["bema_tracker"])
    if swa_tracker is not None and state.get("swa_tracker") is not None:
        swa_tracker.load_state_dict(state["swa_tracker"])
    _restore_rng_state(state.get("rng"))
    return state


# ── MLflow helpers ────────────────────────────────────────────────────────────

def _mlflow_start(enabled: bool, output_dir: Path, params: dict[str, Any]) -> Any:
    if not enabled:
        return None
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise RuntimeError("mlflow not installed") from exc
    tracking_db = output_dir / "mlflow.db"
    artifact_root = output_dir / "mlartifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{tracking_db.resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    exp_name = "sn34_f2_lora"
    if client.get_experiment_by_name(exp_name) is None:
        client.create_experiment(exp_name, artifact_location=artifact_root.resolve().as_uri())
    mlflow.set_experiment(exp_name)
    mlflow.start_run()
    mlflow.log_params(params)
    return mlflow


def _mlflow_metrics(state: Any, prefix: str, metrics: dict[str, Any], step: int) -> None:
    if state is None:
        return
    state.log_metrics(
        {f"{prefix}_{k}": float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(float(v))},
        step=step,
    )


def _mlflow_end(state: Any, output_dir: Path) -> None:
    if state is None:
        return
    rep = output_dir / "train_report.json"
    if rep.exists():
        state.log_artifact(str(rep))
    state.end_run()


# ── Main train function ───────────────────────────────────────────────────────

def train(
    manifest_path: Path,
    output_dir: Path,
    model_id: str = DINO_L_MODEL_ID,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 5e-5,
    weight_decay: float = 0.1,
    seed: int = 34,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    lora_targets: list[str] | None = None,
    kl_weight: float = 0.5,
    mse_weight: float = 0.25,
    brier_weight: float = 0.25,
    label_smoothing: float = 0.05,
    grad_accum_steps: int = 1,
    warmup_steps: int = 300,
    max_grad_norm: float = 1.0,
    num_workers: int = 4,
    sampler_name: str = "none",
    augmentation_level: AugLevel = "l2",
    dcpt_level: AugLevel = "l2",
    swa_epochs: int = 0,
    deep_sup: bool = False,
    deep_sup_weight: float = 0.3,
    use_auxffn: bool = False,
    auxffn_dropout: float = 0.1,
    use_ppl: bool = False,
    rpr_prob: float = 0.5,
    rpr_replacement_ratio: float = 0.5,
    rpr_hybridize_fraction: float = 0.5,
    pcl_weight: float = 0.1,
    pcl_margin: float = 1.0,
    pcl_sample_k: int = 16,
    pcl_proj_dim: int = 128,
    use_scl: bool = False,
    scl_weight: float = 0.05,
    scl_temperature: float = 0.07,
    scl_proj_dim: int = 128,
    drop_path: float = 0.0,
    use_auc_loss: bool = False,
    auc_weight: float = 0.03,
    gas_week_cap_fraction: float = 0.10,
    use_bema: bool = False,
    bema_rho: float = 10.0,
    bema_gamma: float = 1.0,
    bema_eta: float = 0.2,
    bema_kappa: float = 0.5,
    use_swa: bool = False,
    enable_mlflow: bool = False,
    allow_deprecated_manifest: bool = False,
    skip_train_eval: bool = True,
    resume: bool = False,
    resume_path: Path | None = None,
) -> dict[str, Any]:
    # TF32: Ampere+ gets 10-30% faster matmuls with negligible precision loss
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    det_cfg = configure_determinism(seed, strict=True)
    manifest_policy = validate_training_manifest(manifest_path, allow_deprecated=allow_deprecated_manifest)
    current_manifest_sha256 = manifest_hash(manifest_path)
    df = pd.read_parquet(manifest_path)
    train_df = df[df["split"] == "train"].copy()
    val_df   = df[df["split"] == "val"].copy()
    path_check = assert_manifest_paths_exist(train_df)
    print(
        "[train_lora] manifest path check: "
        f"checked={path_check['checked']} roots={path_check['path_roots']}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load DINOv3-L backbone ─────────────────────────────────────────────────
    from transformers import AutoConfig, AutoModel
    cfg      = AutoConfig.from_pretrained(model_id)
    if drop_path > 0.0:
        # DINOv3 (and Dinov2-style) configs expose drop_path_rate; safe set even
        # if attribute didn't pre-exist on this config object.
        cfg.drop_path_rate = float(drop_path)
    backbone = AutoModel.from_pretrained(model_id, config=cfg, torch_dtype=torch.bfloat16)
    if drop_path > 0.0:
        n_set = _enforce_drop_path(backbone, drop_path)
        print(f"[train_lora] drop_path={drop_path} applied to {n_set} layer(s)")
    hidden   = cfg.hidden_size
    n_reg    = int(getattr(cfg, "num_register_tokens", 0) or 0)

    # ── RSLoRA ─────────────────────────────────────────────────────────────────
    from peft import LoraConfig, get_peft_model
    targets = resolve_lora_target_modules(backbone, lora_targets)
    print(f"[train_lora] LoRA target modules: {targets}")
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        use_rslora=True,
        target_modules=targets,
        lora_dropout=lora_dropout,
        bias="none",
        init_lora_weights="gaussian",
    )
    backbone = get_peft_model(backbone, lora_cfg)
    backbone.enable_input_require_grads()
    backbone.gradient_checkpointing_enable()
    backbone.print_trainable_parameters()
    backbone = backbone.to(device)

    # ── MAC head ───────────────────────────────────────────────────────────────
    head = MACHead(hidden, n_reg).to(device)

    # ── Deep supervision: aux heads on last 4 hidden layers (primary head uses last layer) ──
    # Plan-required (NTIRE 2026 / LPT). Dropout 0.2 on aux heads is slightly higher
    # than primary-head 0.15 because aux signals are noisier.
    aux_heads: list[MACHead] = []
    if deep_sup:
        for _ in range(4):
            aux_heads.append(MACHead(hidden, n_reg, dropout=0.2).to(device))

    # ── AuxFFN: LPT inverted-bottleneck feature corrector (training-only) ──
    aux_ffn: AuxFFN | None = None
    if use_auxffn:
        aux_ffn = AuxFFN(hidden_size=hidden, expansion=4, dropout=auxffn_dropout).to(device)

    # ── PPL: patch projector for patch-wise contrastive (training-only) ──
    patch_projector: PatchProjector | None = None
    if use_ppl:
        patch_projector = PatchProjector(in_dim=hidden, proj_dim=pcl_proj_dim).to(device)
    ppl_generator = torch.Generator().manual_seed(seed + 91)
    patch_size = int(getattr(cfg, "patch_size", 16) or 16)

    # ── SCL: image-level supervised contrastive projector (training-only) ──
    n_parts_mac = 1 + n_reg + 1
    feat_dim_mac = n_parts_mac * hidden
    scl_projector: SupConProjector | None = None
    if use_scl:
        scl_projector = SupConProjector(in_dim=feat_dim_mac, proj_dim=scl_proj_dim).to(device)

    # ── Optimizer + scheduler ─────────────────────────────────────────────────
    param_groups = build_adamw_param_groups(backbone, weight_decay)
    param_groups.append({"params": list(head.parameters()), "weight_decay": weight_decay, "group_name": "head"})
    for i, ah in enumerate(aux_heads):
        param_groups.append({"params": list(ah.parameters()), "weight_decay": weight_decay, "group_name": f"aux_{i}"})
    if aux_ffn is not None:
        param_groups.append({"params": list(aux_ffn.parameters()), "weight_decay": weight_decay, "group_name": "auxffn"})
    if patch_projector is not None:
        param_groups.append({"params": list(patch_projector.parameters()), "weight_decay": weight_decay, "group_name": "pcl_proj"})
    if scl_projector is not None:
        param_groups.append({"params": list(scl_projector.parameters()), "weight_decay": weight_decay, "group_name": "scl_proj"})
    optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    n_batches_per_epoch = max(1, math.ceil(len(train_df) / batch_size))
    total_opt_steps = max(1, epochs * math.ceil(n_batches_per_epoch / grad_accum_steps))
    scheduler = build_warmup_cosine_scheduler(optimizer, total_opt_steps, warmup_steps)

    # ── EMA / BEMA / SWA checkpoint race state (active in last `swa_epochs` epochs) ──
    ema_state: dict[str, torch.Tensor] = {}
    ema_n = 0
    EMA_DECAY = 0.999
    bema_tracker: BEMATracker | None = None
    if use_bema:
        bema_tracker = BEMATracker(rho=bema_rho, gamma=bema_gamma, eta=bema_eta, kappa=bema_kappa)
    swa_tracker: SWATracker | None = None
    if use_swa:
        swa_tracker = SWATracker()

    # ── Dataloaders ────────────────────────────────────────────────────────────
    augment_config = HierarchicalAugmentConfig(level=augmentation_level, seed=seed)
    dcpt_config    = HierarchicalAugmentConfig(level=dcpt_level, seed=seed + 17)

    train_batch_sampler = None
    train_shuffle = True
    sampler_summary: dict[str, Any] = {}
    if sampler_name == "hard_bucket":
        train_batch_sampler, sampler_summary = build_family_diverse_batch_sampler(
            train_df, batch_size=batch_size, seed=seed,
            gas_week_cap_fraction=gas_week_cap_fraction,
        )
        train_shuffle = False
        print(
            f"[train_lora] sampler: {sampler_summary['rows']} rows, "
            f"{sampler_summary['families']} families, {sampler_summary['datasets']} datasets, "
            f"GAS={sampler_summary['gas_rows']} rows / {sampler_summary['gas_iso_weeks']} iso-weeks "
            f"(cap={sampler_summary['max_gas_week_per_batch']}/batch={batch_size})"
        )

    train_loader = build_lora_dataloader(
        train_df, batch_size, train_shuffle, train_mode=True, seed=seed,
        num_workers=num_workers, pin_memory=pin_memory,
        augment_config=augment_config, dcpt_config=dcpt_config,
        batch_sampler=train_batch_sampler,
    )
    val_loader = build_lora_dataloader(
        val_df, batch_size, shuffle=False, train_mode=False, seed=seed,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    # ── MLflow ─────────────────────────────────────────────────────────────────
    mlflow_state = _mlflow_start(
        enable_mlflow, output_dir,
        {
            "model_id": model_id, "epochs": epochs, "batch_size": batch_size,
            "lr": lr, "weight_decay": weight_decay, "seed": seed,
            "lora_r": lora_r, "lora_alpha": lora_alpha, "use_rslora": True,
            "lora_targets": str(targets), "kl_weight": kl_weight,
            "mse_weight": mse_weight, "brier_weight": brier_weight,
            "grad_accum_steps": grad_accum_steps, "warmup_steps": warmup_steps,
            "train_resolutions": str(TRAIN_RESOLUTIONS), "eval_resolution": EVAL_RESOLUTION,
            "deep_sup": deep_sup, "swa_epochs": swa_epochs,
            "use_auxffn": use_auxffn, "auxffn_dropout": auxffn_dropout,
            "use_ppl": use_ppl, "ppl_variant": PPL_VARIANT,
            "rpr_prob": rpr_prob,
            "rpr_replacement_ratio": rpr_replacement_ratio, "rpr_hybridize_fraction": rpr_hybridize_fraction,
            "pcl_weight": pcl_weight, "pcl_margin": pcl_margin,
            "pcl_sample_k": pcl_sample_k, "pcl_proj_dim": pcl_proj_dim,
            "use_scl": use_scl, "scl_weight": scl_weight,
            "scl_temperature": scl_temperature, "scl_proj_dim": scl_proj_dim,
            "drop_path": drop_path,
            "use_auc_loss": use_auc_loss, "auc_weight": auc_weight,
            "gas_week_cap_fraction": gas_week_cap_fraction,
            "use_bema": use_bema, "bema_rho": bema_rho, "bema_gamma": bema_gamma,
            "bema_eta": bema_eta, "bema_kappa": bema_kappa, "use_swa": use_swa,
            "augmentation_level": augmentation_level, "dcpt_level": dcpt_level,
            "manifest_policy": manifest_policy["status"],
        },
    )

    best_val_sn34 = -1.0
    best_ckpt = output_dir / "best_lora.safetensors"
    best_cal_sn34 = -1.0
    best_calibrated_ckpt = output_dir / "best_calibrated_lora.safetensors"
    best_calibrated_calibrator: dict[str, Any] = {}
    resume_state_path = resume_path or (output_dir / RESUME_STATE_FILENAME)

    # Stratified deterministic cal/held split of val set for per-epoch calibrated SN34 tracking.
    # Same seed as sweep_resolutions default so the two agree.
    val_labels_for_split = val_df["label"].to_numpy(dtype=np.int64)
    cal_split_seed = 34
    cal_fraction = 0.5
    cal_idx, held_idx = _stratified_split_indices(val_labels_for_split, cal_fraction, cal_split_seed)
    print(
        f"[train_lora] calibrated-best split (seed={cal_split_seed}, frac_cal={cal_fraction}): "
        f"cal={len(cal_idx)}  held={len(held_idx)}"
    )

    history: list[dict[str, Any]] = []
    t_train_start = time.time()
    start_epoch = 1

    if resume:
        if not resume_state_path.exists():
            raise FileNotFoundError(f"--resume requested but resume state is missing: {resume_state_path}")
        resume_state = load_resume_state(
            resume_state_path,
            device=device,
            backbone=backbone,
            head=head,
            aux_heads=aux_heads,
            aux_ffn=aux_ffn,
            patch_projector=patch_projector,
            scl_projector=scl_projector,
            optimizer=optimizer,
            scheduler=scheduler,
            bema_tracker=bema_tracker,
            swa_tracker=swa_tracker,
        )
        start_epoch = int(resume_state.get("epoch_completed", 0)) + 1
        history = list(resume_state.get("history", []))
        best_val_sn34 = float(resume_state.get("best_val_sn34", best_val_sn34))
        best_cal_sn34 = float(resume_state.get("best_cal_sn34", best_cal_sn34))
        resume_manifest_sha = str(resume_state.get("manifest_sha256", ""))
        if resume_manifest_sha and resume_manifest_sha != current_manifest_sha256:
            raise ValueError(
                "resume_state.pt was created with a different manifest. "
                f"resume={resume_manifest_sha} current={current_manifest_sha256}. "
                "Rebuild/copy the same B.2.9 manifest or start a clean run with --no-resume."
            )
        best_calibrated_calibrator = dict(resume_state.get("best_calibrated_calibrator", {}))
        ema_state = dict(resume_state.get("ema_state", {}))
        ema_n = int(resume_state.get("ema_n", ema_n))
        print(
            f"[train_lora] RESUME loaded {resume_state_path} "
            f"(completed_epoch={start_epoch - 1}, next_epoch={start_epoch}, "
            f"best_sn34={best_val_sn34:.4f}, best_cal_sn34={best_cal_sn34:.4f})"
        )
        if start_epoch > epochs:
            print(f"[train_lora] resume already completed epochs={epochs}; writing report only.")

    try:
        for epoch in range(start_epoch, epochs + 1):
            backbone.train()
            head.train()
            for ah in aux_heads:
                ah.train()
            if aux_ffn is not None:
                aux_ffn.train()
            if patch_projector is not None:
                patch_projector.train()
            if scl_projector is not None:
                scl_projector.train()

            epoch_loss = 0.0
            loss_comps_sum: dict[str, float] = {}
            n_steps = 0
            grad_norms_epoch: list[float] = []
            skipped = 0
            swa_epoch = swa_epochs > 0 and epoch > epochs - swa_epochs
            use_deep_sup = deep_sup and not swa_epoch
            optimizer.zero_grad(set_to_none=True)
            t0 = time.time()

            for batch in train_loader:
                pv     = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)
                has_dcpt = "dcpt_pixel_values" in batch
                pv_dist = batch["dcpt_pixel_values"].to(device) if has_dcpt else None

                # ── PPL: Random Patch Replacement on clean (and matched distorted) ──
                patch_labels: torch.Tensor | None = None
                if use_ppl and torch.rand((), generator=ppl_generator).item() < rpr_prob:
                    pv, pv_dist, labels, patch_labels = random_patch_replace(
                        pv, pv_dist, labels,
                        patch_size=patch_size,
                        replacement_ratio=rpr_replacement_ratio,
                        hybridize_fraction=rpr_hybridize_fraction,
                        generator=ppl_generator,
                    )

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_c = backbone(pixel_values=pv, output_hidden_states=use_deep_sup)
                    feat_c, logits_c = head(out_c.last_hidden_state)

                    if has_dcpt:
                        out_d = backbone(pixel_values=pv_dist, output_hidden_states=use_deep_sup)
                        hidden_d = out_d.last_hidden_state
                        if aux_ffn is not None:
                            hidden_d = aux_ffn(hidden_d)
                        feat_d, logits_d = head(hidden_d)
                    else:
                        feat_d, logits_d = feat_c, logits_c

                    loss, comps = lpt_loss(
                        logits_c, logits_d, feat_c, feat_d, labels,
                        kl_weight=kl_weight, mse_weight=mse_weight,
                        brier_weight=brier_weight, label_smoothing=label_smoothing,
                    )

                    # ── PPL: patch-wise contrastive (margin-based) ──
                    if patch_projector is not None and patch_labels is not None:
                        patch_tokens = split_patch_tokens(out_c.last_hidden_state, n_reg)
                        patch_z = patch_projector(patch_tokens.float())
                        pcl_loss_val = patch_contrastive_loss(
                            patch_z,
                            patch_labels.view(patch_z.size(0), -1),
                            margin=pcl_margin,
                            sample_k=pcl_sample_k,
                            generator=ppl_generator,
                        )
                        loss = loss + pcl_weight * pcl_loss_val
                        comps["pcl"] = float(pcl_loss_val.detach().item())

                    # ── SCL: image-level supervised contrastive (Khosla 2020) ──
                    if scl_projector is not None and has_dcpt:
                        z_c = scl_projector(feat_c)
                        z_d = scl_projector(feat_d)
                        z_cat = torch.cat([z_c, z_d], dim=0)
                        labels_cat = torch.cat([labels, labels], dim=0)
                        scl_val = supcon_loss(z_cat, labels_cat, temperature=scl_temperature)
                        loss = loss + scl_weight * scl_val
                        comps["scl"] = float(scl_val.detach().item())

                    # ── Pairwise AUC ranking loss (LOGER 2026) ──
                    if use_auc_loss:
                        auc_val = pairwise_auc_loss(logits_c, labels)
                        if has_dcpt:
                            auc_val = 0.5 * (auc_val + pairwise_auc_loss(logits_d, labels))
                        loss = loss + auc_weight * auc_val
                        comps["auc"] = float(auc_val.detach().item())

                    if use_deep_sup and aux_heads and has_dcpt:
                        # 4 aux heads on hidden_states[-5..-2]; primary head uses [-1] (= last_hidden_state)
                        aux_w = deep_sup_weight / len(aux_heads)
                        for i, ah in enumerate(aux_heads):
                            idx = -(len(aux_heads) + 1) + i
                            _, aux_lc = ah(out_c.hidden_states[idx])
                            _, aux_ld = ah(out_d.hidden_states[idx])
                            aux_ce = (
                                F.cross_entropy(aux_lc, labels, label_smoothing=label_smoothing)
                                + F.cross_entropy(aux_ld, labels, label_smoothing=label_smoothing)
                            ) * 0.5
                            loss = loss + aux_w * aux_ce

                    loss = loss / grad_accum_steps

                loss.backward()
                should_step = (n_steps + 1) % grad_accum_steps == 0 or (n_steps + 1) == len(train_loader)
                if should_step:
                    # Must include EVERY trainable module that's in the optimizer,
                    # otherwise grad explosions in those modules pass clipping invisibly.
                    all_params: list[torch.nn.Parameter] = list(backbone.parameters())
                    all_params += list(head.parameters())
                    for ah in aux_heads:
                        all_params += list(ah.parameters())
                    if aux_ffn is not None:
                        all_params += list(aux_ffn.parameters())
                    if patch_projector is not None:
                        all_params += list(patch_projector.parameters())
                    if scl_projector is not None:
                        all_params += list(scl_projector.parameters())
                    gn = torch.nn.utils.clip_grad_norm_(all_params, max_grad_norm)
                    gn_val = float(gn.detach().cpu()) if isinstance(gn, torch.Tensor) else float(gn)
                    grad_norms_epoch.append(gn_val)
                    if math.isfinite(gn_val):
                        optimizer.step()
                        scheduler.step()
                    else:
                        skipped += 1
                    optimizer.zero_grad(set_to_none=True)

                epoch_loss += float(loss.item()) * grad_accum_steps
                for k, v in comps.items():
                    loss_comps_sum[k] = loss_comps_sum.get(k, 0.0) + v
                n_steps += 1

            # EMA / BEMA / SWA updates in swa phase (one snapshot per epoch)
            if swa_epoch:
                ema_n += 1
                alpha = 1.0 - EMA_DECAY
                # Build the per-epoch snapshot dict once and reuse for all trackers.
                snapshot: dict[str, torch.Tensor] = {}
                for name, param in backbone.named_parameters():
                    if param.requires_grad:
                        snapshot[f"backbone.{name}"] = param.detach()
                for name, param in head.named_parameters():
                    snapshot[f"head.{name}"] = param.detach()

                # Fixed-decay EMA (legacy candidate).
                for key, p in snapshot.items():
                    cpu_p = p.cpu()
                    ema_state[key] = cpu_p if key not in ema_state else (1 - alpha) * ema_state[key] + alpha * cpu_p

                if bema_tracker is not None:
                    bema_tracker.update(snapshot)
                if swa_tracker is not None:
                    swa_tracker.update(snapshot)

            val_metrics, val_records = evaluate_lora(backbone, head, val_loader, device)
            sn34 = float(val_metrics.get("sn34_score", 0.0))

            # Calibrated holdout SN34 — picks a different "best" based on calibration potential.
            cal_holdout = _calibrated_holdout_metrics(val_records, cal_idx, held_idx)
            cal_sn34 = float(cal_holdout["metrics"].get("sn34_score", 0.0))
            cal_brier = float(cal_holdout["metrics"].get("brier_score", 1.0))

            elapsed = time.time() - t0
            epoch_row = {
                "epoch": epoch,
                "train_loss": epoch_loss / max(1, n_steps),
                "loss_components": {k: v / max(1, n_steps) for k, v in loss_comps_sum.items()},
                "lr": float(scheduler.get_last_lr()[0]),
                "grad_norm_mean": float(np.mean(grad_norms_epoch)) if grad_norms_epoch else None,
                "grad_skipped": skipped,
                "val": val_metrics,
                "val_calibrated_holdout": cal_holdout,
                "swa_epoch": swa_epoch,
                "epoch_time_s": round(elapsed, 1),
            }
            history.append(epoch_row)
            _mlflow_metrics(mlflow_state, "val", val_metrics, epoch)
            _mlflow_metrics(mlflow_state, "val_cal", cal_holdout["metrics"], epoch)
            print(
                f"[epoch {epoch:02d}/{epochs}] loss={epoch_row['train_loss']:.4f}  "
                f"sn34={sn34:.4f}  cal_sn34={cal_sn34:.4f}  brier_cal={cal_brier:.4f}  "
                f"lr={epoch_row['lr']:.2e}  gn={epoch_row['grad_norm_mean']:.3f}  t={elapsed:.0f}s"
            )
            if sn34 > best_val_sn34:
                best_val_sn34 = sn34
                save_lora_checkpoint(backbone, head, best_ckpt)
                write_parquet(val_records, output_dir / "best_val_records.parquet")
                print(f"  -> new best raw   sn34={best_val_sn34:.4f}, saved {best_ckpt.name}")
            if cal_sn34 > best_cal_sn34:
                best_cal_sn34 = cal_sn34
                save_lora_checkpoint(backbone, head, best_calibrated_ckpt)
                best_calibrated_calibrator = {
                    "epoch": epoch,
                    "calibrator": cal_holdout["calibrator"],
                    "metrics_holdout": cal_holdout["metrics"],
                    "n_cal": cal_holdout["n_cal"],
                    "n_held": cal_holdout["n_held"],
                    "cal_split_seed": cal_split_seed,
                    "cal_fraction": cal_fraction,
                }
                write_json(output_dir / "best_calibrated_calibrator.json", best_calibrated_calibrator)
                print(f"  -> new best cal'd sn34={best_cal_sn34:.4f}, saved {best_calibrated_ckpt.name}")

            save_resume_state(
                resume_state_path,
                epoch=epoch,
                manifest_path=manifest_path,
                manifest_sha256=current_manifest_sha256,
                backbone=backbone,
                head=head,
                aux_heads=aux_heads,
                aux_ffn=aux_ffn,
                patch_projector=patch_projector,
                scl_projector=scl_projector,
                optimizer=optimizer,
                scheduler=scheduler,
                history=history,
                best_val_sn34=best_val_sn34,
                best_cal_sn34=best_cal_sn34,
                best_calibrated_calibrator=best_calibrated_calibrator,
                ema_state=ema_state,
                ema_n=ema_n,
                bema_tracker=bema_tracker,
                swa_tracker=swa_tracker,
            )
            print(f"  -> resume state saved: {resume_state_path.name} (epoch={epoch})")

    except Exception:
        if mlflow_state is not None:
            mlflow_state.end_run(status="FAILED")
        raise

    # Save EMA / BEMA / SWA candidates from the swa phase (checkpoint race).
    output_dir.mkdir(parents=True, exist_ok=True)
    ema_ckpt: str | None = None
    if ema_state:
        ema_ckpt = str(output_dir / "ema_lora.safetensors")
        save_file({k: v.contiguous() for k, v in ema_state.items()}, ema_ckpt)
        print(f"[train_lora] EMA  checkpoint: {ema_ckpt}")
    bema_ckpt: str | None = None
    if bema_tracker is not None and bema_tracker.bema:
        bema_ckpt = str(output_dir / "bema_lora.safetensors")
        save_file({k: v.contiguous() for k, v in bema_tracker.bema.items()}, bema_ckpt)
        print(f"[train_lora] BEMA checkpoint: {bema_ckpt} (steps={bema_tracker.t})")
    swa_ckpt: str | None = None
    if swa_tracker is not None and swa_tracker.state:
        swa_ckpt = str(output_dir / "swa_lora.safetensors")
        save_file({k: v.contiguous() for k, v in swa_tracker.state.items()}, swa_ckpt)
        print(f"[train_lora] SWA  checkpoint: {swa_ckpt} (n={swa_tracker.n})")

    total_time = time.time() - t_train_start
    report = {
        "status": "pass",
        "manifest_path": str(manifest_path),
        "manifest_sha256": current_manifest_sha256,
        "manifest_policy": manifest_policy,
        "model_id": model_id,
        "hidden_size": hidden,
        "n_registers": n_reg,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "use_rslora": True,
        "lora_targets": targets,
        "epochs": epochs,
        "batch_size": batch_size,
        "train_resolutions": TRAIN_RESOLUTIONS,
        "eval_resolution": EVAL_RESOLUTION,
        "best_val_sn34": best_val_sn34,
        "best_ckpt": str(best_ckpt),
        "best_cal_sn34": best_cal_sn34,
        "best_calibrated_ckpt": str(best_calibrated_ckpt) if best_calibrated_ckpt.exists() else None,
        "best_calibrated_calibrator": best_calibrated_calibrator,
        "ema_ckpt": ema_ckpt,
        "bema_ckpt": bema_ckpt,
        "swa_ckpt": swa_ckpt,
        "deep_sup": deep_sup,
        "swa_epochs": swa_epochs,
        "use_bema": use_bema,
        "bema_rho": bema_rho,
        "bema_gamma": bema_gamma,
        "bema_eta": bema_eta,
        "bema_kappa": bema_kappa,
        "use_swa": use_swa,
        "use_auxffn": use_auxffn,
        "auxffn_dropout": auxffn_dropout,
        "use_ppl": use_ppl,
        "ppl_variant": PPL_VARIANT,
        "rpr_prob": rpr_prob,
        "rpr_replacement_ratio": rpr_replacement_ratio,
        "rpr_hybridize_fraction": rpr_hybridize_fraction,
        "pcl_weight": pcl_weight,
        "pcl_margin": pcl_margin,
        "pcl_sample_k": pcl_sample_k,
        "pcl_proj_dim": pcl_proj_dim,
        "use_scl": use_scl,
        "scl_weight": scl_weight,
        "scl_temperature": scl_temperature,
        "scl_proj_dim": scl_proj_dim,
        "drop_path": drop_path,
        "use_auc_loss": use_auc_loss,
        "auc_weight": auc_weight,
        "gas_week_cap_fraction": gas_week_cap_fraction,
        "sampler_summary": sampler_summary,
        "total_time_s": round(total_time, 1),
        "history": history,
        "resume_state": str(resume_state_path) if resume_state_path.exists() else None,
        "resumed": bool(resume),
        "determinism": determinism_report(det_cfg),
    }
    write_json(output_dir / "train_report.json", report)
    _mlflow_end(mlflow_state, output_dir)
    return report


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(description="F.2 DINOv3-L RSLoRA fine-tuning.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_C2_SPLIT_MANIFEST)
    p.add_argument("--output-dir", type=Path, default=project_root() / "runs/experiments/f2_lora")
    p.add_argument("--model-id", default=DINO_L_MODEL_ID)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=34)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--kl-weight", type=float, default=0.5)
    p.add_argument("--mse-weight", type=float, default=0.25)
    p.add_argument("--brier-weight", type=float, default=0.25)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--sampler", choices=("none", "hard_bucket"), default="none")
    p.add_argument("--augmentation-level", choices=("off", "l1", "l2", "l3", "l4", "l5", "mixed", "lpt"), default="l2")
    p.add_argument("--dcpt-level", choices=("off", "l1", "l2", "l3", "l4", "l5", "mixed", "lpt"), default="l2")
    p.add_argument("--swa-epochs", type=int, default=0)
    p.add_argument("--deep-sup", action="store_true")
    p.add_argument("--deep-sup-weight", type=float, default=0.3)
    p.add_argument("--use-auxffn", action="store_true",
                   help="LPT inverted-bottleneck feature corrector on distorted-branch hidden states (training-only).")
    p.add_argument("--auxffn-dropout", type=float, default=0.1)
    p.add_argument("--use-ppl", action="store_true",
                   help="Panoptic Patch Learning (ICLR 2026): RPR + patch-wise contrastive loss.")
    p.add_argument("--rpr-prob", type=float, default=0.5,
                   help="Per-batch probability that Random Patch Replacement triggers.")
    p.add_argument("--rpr-replacement-ratio", type=float, default=0.5,
                   help="Fraction of patches per hybrid sample to replace with fake-source patches.")
    p.add_argument("--rpr-hybridize-fraction", type=float, default=0.5,
                   help="Fraction of real-labelled samples in batch to hybridize.")
    p.add_argument("--pcl-weight", type=float, default=0.1,
                   help="Weight of patch-wise contrastive loss in total objective.")
    p.add_argument("--pcl-margin", type=float, default=1.0)
    p.add_argument("--pcl-sample-k", type=int, default=16)
    p.add_argument("--pcl-proj-dim", type=int, default=128)
    p.add_argument("--use-scl", action="store_true",
                   help="Khosla 2020 supervised contrastive loss on image-level pooled features.")
    p.add_argument("--scl-weight", type=float, default=0.05)
    p.add_argument("--scl-temperature", type=float, default=0.07)
    p.add_argument("--scl-proj-dim", type=int, default=128)
    p.add_argument("--drop-path", type=float, default=0.0,
                   help="Stochastic depth rate (0.1 = 10%) applied flat across DINOv3 transformer layers.")
    p.add_argument("--use-auc-loss", action="store_true",
                   help="LOGER-style pairwise AUC ranking loss (low-weight auxiliary).")
    p.add_argument("--auc-weight", type=float, default=0.03)
    p.add_argument("--gas-week-cap-fraction", type=float, default=0.10,
                   help="Per-batch cap on samples per GAS-Station ISO week (fraction of batch_size).")
    p.add_argument("--use-bema", action="store_true",
                   help="Bias-Corrected EMA candidate (NeurIPS 2025 / arXiv 2508.00180); active during swa epochs.")
    p.add_argument("--bema-rho", type=float, default=10.0)
    p.add_argument("--bema-gamma", type=float, default=1.0)
    p.add_argument("--bema-eta", type=float, default=0.2)
    p.add_argument("--bema-kappa", type=float, default=0.5)
    p.add_argument("--use-swa", action="store_true",
                   help="Equal-weighted (uniform) parameter average candidate; active during swa epochs.")
    p.add_argument("--enable-mlflow", action="store_true")
    p.add_argument("--allow-deprecated-manifest", action="store_true")
    p.add_argument("--skip-train-eval", action="store_true", default=True)
    p.add_argument("--resume", action="store_true",
                   help="Resume from <output-dir>/resume_state.pt (or --resume-path).")
    p.add_argument("--resume-path", type=Path, default=None,
                   help="Explicit resume_state.pt path. Defaults to <output-dir>/resume_state.pt.")
    args = p.parse_args()

    report = train(
        args.manifest,
        args.output_dir,
        model_id=args.model_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        kl_weight=args.kl_weight,
        mse_weight=args.mse_weight,
        brier_weight=args.brier_weight,
        label_smoothing=args.label_smoothing,
        grad_accum_steps=args.grad_accum_steps,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        num_workers=args.num_workers,
        sampler_name=args.sampler,
        augmentation_level=args.augmentation_level,
        dcpt_level=args.dcpt_level,
        swa_epochs=args.swa_epochs,
        deep_sup=args.deep_sup,
        deep_sup_weight=args.deep_sup_weight,
        use_auxffn=args.use_auxffn,
        auxffn_dropout=args.auxffn_dropout,
        use_ppl=args.use_ppl,
        rpr_prob=args.rpr_prob,
        rpr_replacement_ratio=args.rpr_replacement_ratio,
        rpr_hybridize_fraction=args.rpr_hybridize_fraction,
        pcl_weight=args.pcl_weight,
        pcl_margin=args.pcl_margin,
        pcl_sample_k=args.pcl_sample_k,
        pcl_proj_dim=args.pcl_proj_dim,
        use_scl=args.use_scl,
        scl_weight=args.scl_weight,
        scl_temperature=args.scl_temperature,
        scl_proj_dim=args.scl_proj_dim,
        drop_path=args.drop_path,
        use_auc_loss=args.use_auc_loss,
        auc_weight=args.auc_weight,
        gas_week_cap_fraction=args.gas_week_cap_fraction,
        use_bema=args.use_bema,
        bema_rho=args.bema_rho,
        bema_gamma=args.bema_gamma,
        bema_eta=args.bema_eta,
        bema_kappa=args.bema_kappa,
        use_swa=args.use_swa,
        enable_mlflow=args.enable_mlflow,
        allow_deprecated_manifest=args.allow_deprecated_manifest,
        skip_train_eval=args.skip_train_eval,
        resume=args.resume,
        resume_path=args.resume_path,
    )
    print(f"[train_lora] done.  best_val_sn34={report['best_val_sn34']:.4f}")
    print(f"[train_lora] report: {args.output_dir / 'train_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
