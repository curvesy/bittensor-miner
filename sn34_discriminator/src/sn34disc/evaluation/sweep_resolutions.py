"""F.2 post-training inference resolution sweep.

For each candidate resolution (default {384, 448, 512}):
  1. Build a fresh val DataLoader at that resolution.
  2. Forward the trained model, collect raw logits + labels.
  3. Fit a fresh T+bias calibrator on those logits.
  4. Refit the alpha logit-shift on top of the T+bias output.
  5. Measure per-image inference latency on the candidate device.
  6. Compute calibrated SN34 / MCC / Brier / Acc.

Then pick the winner by calibrated SN34, breaking ties by Brier (lower is
better) and runtime (lower is better). Writes a single JSON report.

Supports any of the saved checkpoints from the BEMA race:
  raw  -> best_lora.safetensors
  ema  -> ema_lora.safetensors
  bema -> bema_lora.safetensors
  swa  -> swa_lora.safetensors

Usage:
  python -m sn34disc.evaluation.sweep_resolutions \\
      --train-report runs/experiments/f2_lora/train_report.json \\
      --candidate raw \\
      --resolutions 384,448,512 \\
      --report runs/experiments/f2_lora/resolution_sweep.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

from sn34disc.calibration.logit_calibrator import fit_calibrator
from sn34disc.calibration.logit_shift_alpha import fit_alpha
from sn34disc.data.common import write_json
from sn34disc.evaluation.metrics import compute_binary_metrics, logits_to_probs
from sn34disc.training.train_lora import (
    DINO_L_MODEL_ID,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MACHead,
)


CHECKPOINT_FILES = {
    "raw": "best_lora.safetensors",
    "calibrated": "best_calibrated_lora.safetensors",
    "ema": "ema_lora.safetensors",
    "bema": "bema_lora.safetensors",
    "swa": "swa_lora.safetensors",
}


class _EvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        img = Image.open(row["local_path"]).convert("RGB")
        return {
            "image": img,
            "label": int(row["label"]),
            "dataset": str(row["dataset"]),
            "media_type": str(row["media_type"]),
            "sample_id": str(row["sample_id"]),
        }


def _preprocess(img: Image.Image, res: int) -> torch.Tensor:
    img = img.resize((res, res), Image.BICUBIC)
    t = TF.to_tensor(img)
    return TF.normalize(t, mean=IMAGENET_MEAN, std=IMAGENET_STD)


def _make_collate(resolution: int):
    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "pixel_values": torch.stack([_preprocess(it["image"], resolution) for it in items]),
            "labels": torch.tensor([it["label"] for it in items], dtype=torch.long),
            "media_type": [it["media_type"] for it in items],
        }
    return collate


def _load_train_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _stratified_split_indices(labels: np.ndarray, frac_cal: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-class stratified deterministic split into (cal_idx, held_idx).

    Uses np.random.Generator with the given seed; identical seed -> identical split.
    """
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
    cal = np.sort(np.concatenate(cal_parts))
    held = np.sort(np.concatenate(held_parts))
    return cal, held


def _resolve_path(value: str, anchor: Path) -> Path:
    p = Path(value)
    if p.is_absolute() and p.exists():
        return p
    for c in (p, anchor.parent / p, anchor.parent / Path(p).name):
        if c.exists():
            return c
    return p


def build_model_from_report(
    report: dict[str, Any],
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, MACHead]:
    """Reconstruct the F.2 PEFT-trained model from a training report + checkpoint."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModel

    model_id = str(report.get("model_id", DINO_L_MODEL_ID))
    lora_r = int(report.get("lora_r", 32))
    lora_alpha = int(report.get("lora_alpha", 64))
    lora_dropout = float(report.get("lora_dropout", 0.05))
    lora_targets = report.get("lora_targets") or ["query", "key", "value", "dense"]

    cfg = AutoConfig.from_pretrained(model_id)
    backbone = AutoModel.from_pretrained(model_id, config=cfg, torch_dtype=torch.bfloat16)
    backbone = get_peft_model(
        backbone,
        LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            use_rslora=True, bias="none", target_modules=lora_targets,
        ),
    )
    n_reg = int(cfg.to_dict().get("num_register_tokens", 0) or 0)
    head = MACHead(hidden_size=int(cfg.hidden_size), n_registers=n_reg, dropout=0.0)

    state = load_file(str(checkpoint_path))
    backbone_state = {k[len("backbone.") :]: v for k, v in state.items() if k.startswith("backbone.")}
    head_state = {k[len("head.") :]: v for k, v in state.items() if k.startswith("head.")}
    n_lora_in_state = sum(1 for k in backbone_state if "lora" in k.lower())
    if n_lora_in_state == 0:
        raise RuntimeError(
            f"checkpoint {checkpoint_path} contains no LoRA tensors — cannot evaluate."
        )
    missing_b, unexpected_b = backbone.load_state_dict(backbone_state, strict=False)
    lora_unexpected = [k for k in unexpected_b if "lora" in k.lower()]
    lora_missing = [k for k in missing_b if "lora" in k.lower()]
    if lora_unexpected:
        raise RuntimeError(f"unexpected LoRA keys: {lora_unexpected[:5]}")
    if lora_missing:
        raise RuntimeError(
            f"missing LoRA keys (target_modules mismatch?): {len(lora_missing)} keys, first 5: {lora_missing[:5]}"
        )
    head.load_state_dict(head_state, strict=True)

    return backbone.to(device).eval(), head.to(device).eval()


@torch.no_grad()
def collect_logits(
    backbone: nn.Module,
    head: MACHead,
    df: pd.DataFrame,
    resolution: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Returns (logits, labels, media_types, sec_per_image)."""
    loader = DataLoader(
        _EvalDataset(df),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_make_collate(resolution),
        pin_memory=device.type == "cuda",
    )
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_media: list[str] = []
    n_imgs = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        pv = batch["pixel_values"].to(device, non_blocking=True)
        out = backbone(pixel_values=pv)
        _, logits = head(out.last_hidden_state)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(batch["labels"].numpy())
        all_media.extend(batch["media_type"])
        n_imgs += pv.size(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
        np.asarray(all_media, dtype=object),
        float(elapsed) / max(1, n_imgs),
    )


def evaluate_resolution(
    backbone: nn.Module,
    head: MACHead,
    val_df: pd.DataFrame,
    resolution: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    cal_idx: np.ndarray,
    held_idx: np.ndarray,
) -> dict[str, Any]:
    """Forward over val_df once at this resolution. Fit T+bias+alpha on the
    cal slice. Report final metrics on the held-out slice (no leak).
    """
    logits, labels, media, sec_per_image = collect_logits(
        backbone, head, val_df, resolution, batch_size, num_workers, device,
    )
    if cal_idx.max() >= len(labels) or held_idx.max() >= len(labels):
        raise RuntimeError("split indices exceed val length — manifest changed under sweep?")

    cal_logits = logits[cal_idx]
    cal_labels = labels[cal_idx]
    cal_media = media[cal_idx]
    held_logits = logits[held_idx]
    held_labels = labels[held_idx]
    held_media = media[held_idx]

    raw_metrics = compute_binary_metrics(held_labels, logits_to_probs(held_logits), held_media).to_dict()

    # 1) T + bias on cal slice.
    calibrator, cal_report = fit_calibrator(cal_logits, cal_labels, use_bias=True)
    if cal_report.get("status", "") == "skipped_insufficient_class_coverage":
        held_after_tbias = held_logits
        cal_after_tbias = cal_logits
    else:
        with torch.no_grad():
            held_after_tbias = calibrator(torch.from_numpy(held_logits).float()).cpu().numpy()
            cal_after_tbias = calibrator(torch.from_numpy(cal_logits).float()).cpu().numpy()
    cal_metrics_holdout = compute_binary_metrics(
        held_labels, logits_to_probs(held_after_tbias), held_media,
    ).to_dict()

    # 2) Alpha logit-shift, ALSO fit on cal slice (post T+bias logits).
    alpha, alpha_report = fit_alpha(cal_after_tbias, cal_labels)
    alpha = float(alpha)
    # fit_alpha convention: shifted[:, 0] -= alpha; shifted[:, 1] += alpha.
    shifted_held = held_after_tbias.copy()
    shifted_held[:, 0] -= alpha
    shifted_held[:, 1] += alpha
    final_metrics = compute_binary_metrics(
        held_labels, logits_to_probs(shifted_held), held_media,
    ).to_dict()

    return {
        "resolution": int(resolution),
        "n_images_total": int(len(labels)),
        "n_images_cal": int(len(cal_labels)),
        "n_images_held": int(len(held_labels)),
        "sec_per_image": sec_per_image,
        "ms_per_image": sec_per_image * 1000.0,
        "raw_metrics_holdout": {k: float(v) if isinstance(v, (int, float)) else v for k, v in raw_metrics.items()},
        "calibrator": {
            "temperature": float(cal_report.get("temperature", 1.0)),
            "bias": [float(v) for v in cal_report.get("bias", [0.0, 0.0])],
            "alpha": alpha,
            "status_calibrator": cal_report.get("status"),
            "alpha_report": {k: (float(v) if isinstance(v, (int, float)) else v)
                             for k, v in (alpha_report or {}).items() if k != "before" and k != "after"},
        },
        "tbias_metrics_holdout": {k: float(v) if isinstance(v, (int, float)) else v for k, v in cal_metrics_holdout.items()},
        "final_metrics": {k: float(v) if isinstance(v, (int, float)) else v for k, v in final_metrics.items()},
    }


def sweep(
    train_report_path: Path,
    candidate: str,
    resolutions: list[int],
    batch_size: int = 32,
    num_workers: int = 4,
    cal_fraction: float = 0.5,
    split_seed: int = 34,
) -> dict[str, Any]:
    if candidate not in CHECKPOINT_FILES:
        raise ValueError(f"unknown candidate: {candidate}; pick from {sorted(CHECKPOINT_FILES)}")
    report = _load_train_report(train_report_path)

    ckpt_filename = CHECKPOINT_FILES[candidate]
    ckpt_path = train_report_path.parent / ckpt_filename
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint for candidate={candidate}: {ckpt_path}")

    manifest_path = _resolve_path(report["manifest_path"], train_report_path)
    df = pd.read_parquet(manifest_path)
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)

    # Stratified deterministic split into cal (calibration) and held (reporting).
    val_labels = val_df["label"].to_numpy(dtype=np.int64)
    cal_idx, held_idx = _stratified_split_indices(val_labels, cal_fraction, split_seed)
    print(
        f"[sweep_resolutions] cal/held split (seed={split_seed}, frac_cal={cal_fraction}): "
        f"cal={len(cal_idx)} (real={int((val_labels[cal_idx]==0).sum())}, "
        f"fake={int((val_labels[cal_idx]==1).sum())}), "
        f"held={len(held_idx)} (real={int((val_labels[held_idx]==0).sum())}, "
        f"fake={int((val_labels[held_idx]==1).sum())})"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, head = build_model_from_report(report, ckpt_path, device)

    per_resolution: list[dict[str, Any]] = []
    for r in resolutions:
        print(f"[sweep_resolutions] resolution={r} ...")
        per_resolution.append(
            evaluate_resolution(
                backbone, head, val_df, int(r), batch_size, num_workers, device,
                cal_idx=cal_idx, held_idx=held_idx,
            )
        )

    def _key(entry: dict[str, Any]) -> tuple[float, float, float]:
        m = entry["final_metrics"]
        # rank by SN34 desc, then Brier asc, then runtime asc
        return (-float(m.get("sn34_score", 0.0)), float(m.get("brier_score", 1.0)), float(entry["sec_per_image"]))

    ranked = sorted(per_resolution, key=_key)
    winner = ranked[0]

    return {
        "status": "pass",
        "stage": "F.2 post-training resolution sweep",
        "train_report": str(train_report_path),
        "candidate": candidate,
        "checkpoint": str(ckpt_path),
        "resolutions": list(resolutions),
        "cal_fraction": float(cal_fraction),
        "split_seed": int(split_seed),
        "per_resolution": per_resolution,
        "winner": {
            "resolution": int(winner["resolution"]),
            "sn34_score": float(winner["final_metrics"].get("sn34_score", 0.0)),
            "brier_score": float(winner["final_metrics"].get("brier_score", 0.0)),
            "ms_per_image": float(winner["ms_per_image"]),
            "calibrator": winner["calibrator"],
        },
    }


def sweep_all_candidates(
    train_report_path: Path,
    resolutions: list[int],
    batch_size: int = 32,
    num_workers: int = 4,
    cal_fraction: float = 0.5,
    split_seed: int = 34,
) -> dict[str, Any]:
    """Run sweep() for every available checkpoint candidate, then pick a global winner.

    The global winner is the (candidate, resolution) tuple with best (SN34 desc,
    Brier asc, runtime asc) computed on the held-out slice with calibration
    fitted on cal slice. Skips candidates whose safetensors file doesn't exist.
    """
    per_candidate: dict[str, dict[str, Any]] = {}
    available: list[str] = []
    for cand, fname in CHECKPOINT_FILES.items():
        if (train_report_path.parent / fname).exists():
            available.append(cand)
    if not available:
        raise FileNotFoundError(
            f"no checkpoints found in {train_report_path.parent} (looked for "
            f"{', '.join(CHECKPOINT_FILES.values())})"
        )

    for cand in available:
        print(f"\n[sweep_all] === candidate={cand} ===")
        per_candidate[cand] = sweep(
            train_report_path=train_report_path,
            candidate=cand,
            resolutions=resolutions,
            batch_size=batch_size,
            num_workers=num_workers,
            cal_fraction=cal_fraction,
            split_seed=split_seed,
        )

    # Flatten (candidate, resolution_entry) pairs and pick global winner.
    flat: list[tuple[str, dict[str, Any]]] = []
    for cand, res_run in per_candidate.items():
        for entry in res_run["per_resolution"]:
            flat.append((cand, entry))

    def _key(item: tuple[str, dict[str, Any]]) -> tuple[float, float, float]:
        _, entry = item
        m = entry["final_metrics"]
        return (-float(m.get("sn34_score", 0.0)),
                float(m.get("brier_score", 1.0)),
                float(entry["sec_per_image"]))

    flat_sorted = sorted(flat, key=_key)
    win_cand, win_entry = flat_sorted[0]
    win_ckpt = train_report_path.parent / CHECKPOINT_FILES[win_cand]
    cal_doc = win_entry["calibrator"]

    selected = {
        "schema_version": "1",
        "train_report": str(train_report_path),
        "candidate": win_cand,
        "checkpoint": str(win_ckpt),
        "resolution": int(win_entry["resolution"]),
        "calibrator": {
            "temperature": float(cal_doc["temperature"]),
            "bias": [float(v) for v in cal_doc["bias"]],
            "alpha": float(cal_doc["alpha"]),
        },
        "metrics_holdout": {
            "sn34_score": float(win_entry["final_metrics"].get("sn34_score", 0.0)),
            "brier_score": float(win_entry["final_metrics"].get("brier_score", 0.0)),
            "mcc": float(win_entry["final_metrics"].get("mcc", 0.0)),
            "accuracy": float(win_entry["final_metrics"].get("accuracy", 0.0)),
            "ms_per_image": float(win_entry["ms_per_image"]),
        },
        "cal_fraction": float(cal_fraction),
        "split_seed": int(split_seed),
        "candidates_evaluated": available,
    }
    return {
        "status": "pass",
        "stage": "F.2 post-training sweep across candidates",
        "selected": selected,
        "per_candidate": per_candidate,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="F.2 post-training resolution sweep + per-res calibration.")
    p.add_argument("--train-report", type=Path, required=True)
    p.add_argument("--candidate", choices=sorted(CHECKPOINT_FILES.keys()), default="raw",
                   help="Single candidate to sweep (ignored if --all-candidates).")
    p.add_argument("--all-candidates", action="store_true",
                   help="Sweep every available checkpoint (raw/ema/bema/swa) and pick the global winner.")
    p.add_argument("--resolutions", default="384,448,512",
                   help="Comma-separated list of resolutions to sweep.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--cal-fraction", type=float, default=0.5,
                   help="Fraction of val to use for calibration (rest is held-out).")
    p.add_argument("--split-seed", type=int, default=34)
    p.add_argument("--report", type=Path, default=None,
                   help="Per-candidate (or single-candidate) detailed report.")
    p.add_argument("--selected", type=Path, default=None,
                   help="Path to write selected_candidate.json (for --all-candidates).")
    args = p.parse_args()

    resolutions = [int(v) for v in str(args.resolutions).split(",") if v.strip()]
    if args.all_candidates:
        out = sweep_all_candidates(
            train_report_path=args.train_report,
            resolutions=resolutions,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            cal_fraction=args.cal_fraction,
            split_seed=args.split_seed,
        )
        if args.report:
            write_json(args.report, out)
        if args.selected:
            write_json(args.selected, out["selected"])
        sel = out["selected"]
        m = sel["metrics_holdout"]
        print(
            f"[sweep_resolutions] global winner: cand={sel['candidate']} "
            f"res={sel['resolution']} sn34={m['sn34_score']:.4f} brier={m['brier_score']:.4f} "
            f"ms/img={m['ms_per_image']:.2f} (T={sel['calibrator']['temperature']:.4f}, "
            f"alpha={sel['calibrator']['alpha']:+.4f})"
        )
    else:
        out = sweep(
            train_report_path=args.train_report,
            candidate=args.candidate,
            resolutions=resolutions,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            cal_fraction=args.cal_fraction,
            split_seed=args.split_seed,
        )
        if args.report:
            write_json(args.report, out)
        w = out["winner"]
        print(
            f"[sweep_resolutions] winner: res={w['resolution']} sn34={w['sn34_score']:.4f} "
            f"brier={w['brier_score']:.4f} ms/img={w['ms_per_image']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
