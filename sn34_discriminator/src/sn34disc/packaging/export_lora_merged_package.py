"""F.2 LoRA-merged package exporter.

Workflow (2026 PEFT best practice):
  1. Reconstruct the PEFT-trained model (DINOv3-L + LoRA + MACHead).
  2. Load training-time `best_lora.safetensors` (LoRA adapter params + head).
  3. Call `peft_model.merge_and_unload(safe_merge=True)` to bake LoRA into base weights.
  4. Save merged base via `save_pretrained(safe_serialization=True)`, rename to backbone.safetensors.
  5. Save head + calibration as trainable_params.safetensors.
  6. Render model.py from the LoRA-MAC template (no peft import).
  7. Inline parity check: PEFT-trained logits vs rendered-package logits on identical batch.

Submission-package contract:
  - Package never imports peft.
  - Backbone weights are the merged base-model state dict.
  - Head is the F.2 MACHead.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoImageProcessor, AutoModel

from sn34disc.packaging.common import sha256_file, write_json
from sn34disc.packaging.render_lora_mac_model_py import LORA_MAC_MODEL_PY
from sn34disc.training.train_lora import DINO_L_MODEL_ID, MACHead


PARITY_TOLERANCE_FP32 = 1e-4
PARITY_BATCH_SIZE = 4
PARITY_SEED = 34
PARITY_REAL_BATCH_SIZES = (1, 8, 32)
PARITY_N_REAL_IMAGES = 32


def _load_train_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        report = json.load(f)
    if not isinstance(report, dict):
        raise ValueError(f"train report must be a JSON object: {path}")
    return report


def _split_state(state: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    backbone_state: dict[str, torch.Tensor] = {}
    head_state: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if key.startswith("backbone."):
            backbone_state[key[len("backbone.") :]] = tensor
        elif key.startswith("head."):
            head_state[key[len("head.") :]] = tensor
        else:
            raise KeyError(f"unexpected checkpoint key: {key}")
    return backbone_state, head_state


def _build_peft_backbone(
    model_id: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    lora_targets: list[str] | None,
) -> nn.Module:
    base = AutoModel.from_pretrained(model_id, local_files_only=True)
    targets = lora_targets or ["query", "key", "value", "output.dense", "intermediate.dense"]
    cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        use_rslora=True,
        bias="none",
        target_modules=targets,
    )
    return get_peft_model(base, cfg)


def _resolve_path(value: str | Path, anchor: Path) -> Path:
    path = Path(value)
    if path.is_absolute() and path.exists():
        return path
    for candidate in (path, anchor.parent / path, Path.cwd() / path, Path.cwd().parent / path):
        if candidate.exists():
            return candidate
    return path


def _ensure_snapshot(model_id: str, revision: str | None, local_files_only: bool) -> Path:
    return Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
            local_files_only=local_files_only,
        )
    )


def _inspect_snapshot(snapshot: Path) -> dict[str, Any]:
    processor = AutoImageProcessor.from_pretrained(str(snapshot), local_files_only=True)
    config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
    return {
        "image_mean": list(processor.image_mean),
        "image_std": list(processor.image_std),
        "hidden_size": int(config.hidden_size),
        "num_register_tokens": int(config.to_dict().get("num_register_tokens", 0) or 0),
    }


def _save_merged_backbone(merged: nn.Module, out_path: Path) -> None:
    state = {k: v.detach().cpu().contiguous() for k, v in merged.state_dict().items()}
    save_file(state, str(out_path))


def _save_head(head: nn.Module, out_path: Path) -> None:
    state = {f"head.{k}": v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    save_file(state, str(out_path))


def _calibration_from_report(report: dict[str, Any]) -> dict[str, Any]:
    history = report.get("history") or []
    locked = None
    for entry in reversed(history):
        if isinstance(entry, dict) and isinstance(entry.get("locked_eval"), dict):
            locked = entry["locked_eval"]
            break
    if locked is not None:
        cal = locked.get("calibrator", {})
        return {
            "temperature": float(cal.get("temperature", 1.0)),
            "bias": [float(v) for v in cal.get("bias", [0.0, 0.0])],
            "alpha": float(cal.get("alpha", 0.0)),
            "resolution": int(locked.get("resolution", report.get("eval_resolution", 384))),
        }
    return {
        "temperature": 1.0,
        "bias": [0.0, 0.0],
        "alpha": 0.0,
        "resolution": int(report.get("eval_resolution", 384)),
    }


def _load_package(package_dir: Path, image_size: int, image_mean: list[float], image_std: list[float],
                  calibrator_temperature: float, calibrator_bias: list[float], calibrator_alpha: float):
    sys_path_inserted = False
    import sys
    if str(package_dir) not in sys.path:
        sys.path.insert(0, str(package_dir))
        sys_path_inserted = True
    try:
        import importlib
        if "model" in sys.modules:
            del sys.modules["model"]
        package_model = importlib.import_module("model")
    finally:
        if sys_path_inserted:
            sys.path.remove(str(package_dir))
    return package_model.load_model(
        weights_path=str(package_dir / "trainable_params.safetensors"),
        num_classes=2,
        image_size=image_size,
        image_mean=image_mean,
        image_std=image_std,
        backbone_file="backbone.safetensors",
        calibrator_temperature=calibrator_temperature,
        calibrator_bias=calibrator_bias,
        calibrator_alpha=calibrator_alpha,
    ).cpu().eval()


def _peft_calibrated(peft_backbone, peft_head, x_norm, T, bias, alpha):
    """Run PEFT-trained backbone+head on already-normalized inputs and apply T/bias/alpha."""
    out = peft_backbone(pixel_values=x_norm)
    _, raw = peft_head(out.last_hidden_state)
    calibrated = (
        raw.float() / float(T)
        + torch.tensor(bias).view(1, 2)
        - torch.tensor([alpha, -alpha]).view(1, 2)
    )
    return calibrated


def _real_image_uint8_batch(val_df, image_size: int, n: int, seed: int) -> torch.Tensor | None:
    """Load up to n real images from val_df, resize to (image_size, image_size), return uint8 NCHW tensor.
    Returns None if the manifest can't be loaded (parity falls back to random)."""
    if val_df is None or len(val_df) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(val_df), size=min(n, len(val_df)), replace=False)
    tensors: list[torch.Tensor] = []
    from PIL import Image
    for i in idx:
        path = str(val_df.iloc[int(i)]["local_path"])
        try:
            img = Image.open(path).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
        except Exception:
            continue
        arr = np.asarray(img, dtype=np.uint8)  # HxWx3
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
    if not tensors:
        return None
    return torch.stack(tensors, dim=0)  # [N, 3, H, W] uint8


def _parity_check(
    package_dir: Path,
    peft_backbone: nn.Module,
    peft_head: MACHead,
    image_size: int,
    image_mean: list[float],
    image_std: list[float],
    calibrator_temperature: float,
    calibrator_bias: list[float],
    calibrator_alpha: float,
    n_registers: int,
    val_df=None,
    tolerance: float = PARITY_TOLERANCE_FP32,
) -> dict[str, Any]:
    """Verify rendered-package logits match the PEFT-trained logits.

    Strong parity:
      - Real manifest images at the selected resolution (when val_df is provided)
      - Plus a deterministic random batch as a control (catches preprocessing drift)
      - Multiple batch sizes 1/8/32 to catch any batch-shape sensitivity
      - fp32, CPU, inference_mode
    """
    package = _load_package(
        package_dir, image_size, image_mean, image_std,
        calibrator_temperature, calibrator_bias, calibrator_alpha,
    )
    mean_t = torch.tensor(image_mean).view(1, 3, 1, 1)
    std_t = torch.tensor(image_std).view(1, 3, 1, 1)

    sub_results: list[dict[str, Any]] = []

    # Block 1 — real manifest images.
    real_uint8 = _real_image_uint8_batch(val_df, image_size, PARITY_N_REAL_IMAGES, PARITY_SEED)
    if real_uint8 is not None:
        with torch.inference_mode():
            for bsz in PARITY_REAL_BATCH_SIZES:
                if bsz > real_uint8.size(0):
                    continue
                x_uint8 = real_uint8[:bsz]
                x_norm = (x_uint8.float() / 255.0 - mean_t) / std_t
                peft_logits = _peft_calibrated(
                    peft_backbone, peft_head, x_norm,
                    calibrator_temperature, calibrator_bias, calibrator_alpha,
                ).float()
                pkg_logits = package(x_uint8).float()
                diff = (peft_logits - pkg_logits).abs()
                sub_results.append({
                    "kind": "real",
                    "batch_size": int(bsz),
                    "max_abs_diff": float(diff.max().item()),
                    "mean_abs_diff": float(diff.mean().item()),
                    "prediction_agreement": float((peft_logits.argmax(1) == pkg_logits.argmax(1)).float().mean().item()),
                })

    # Block 2 — deterministic random uint8 control (covers preprocessing).
    g = torch.Generator(device="cpu").manual_seed(PARITY_SEED)
    x_uint8 = torch.randint(0, 256, (PARITY_BATCH_SIZE, 3, image_size, image_size), generator=g, dtype=torch.uint8)
    with torch.inference_mode():
        x_norm = (x_uint8.float() / 255.0 - mean_t) / std_t
        peft_logits = _peft_calibrated(
            peft_backbone, peft_head, x_norm,
            calibrator_temperature, calibrator_bias, calibrator_alpha,
        ).float()
        pkg_logits = package(x_uint8).float()
        diff = (peft_logits - pkg_logits).abs()
        sub_results.append({
            "kind": "random",
            "batch_size": int(PARITY_BATCH_SIZE),
            "max_abs_diff": float(diff.max().item()),
            "mean_abs_diff": float(diff.mean().item()),
            "prediction_agreement": float((peft_logits.argmax(1) == pkg_logits.argmax(1)).float().mean().item()),
        })

    max_abs_overall = max(r["max_abs_diff"] for r in sub_results)
    min_agree = min(r["prediction_agreement"] for r in sub_results)
    status = "pass" if (max_abs_overall <= tolerance and min_agree == 1.0) else "fail"
    return {
        "status": status,
        "tolerance": tolerance,
        "max_abs_diff": float(max_abs_overall),
        "mean_abs_diff": float(np.mean([r["mean_abs_diff"] for r in sub_results])),
        "min_prediction_agreement": float(min_agree),
        "n_subtests": len(sub_results),
        "subtests": sub_results,
        "real_images_used": int(real_uint8.size(0)) if real_uint8 is not None else 0,
    }


def export_lora_merged_package(
    train_report_path: Path,
    output_dir: Path,
    revision: str | None = None,
    local_files_only: bool = True,
    selected_path: Path | None = None,
    allow_unselected: bool = False,
) -> dict[str, Any]:
    train_report_path = Path(train_report_path)
    train_report = _load_train_report(train_report_path)

    model_id = str(train_report.get("model_id", DINO_L_MODEL_ID))
    lora_r = int(train_report.get("lora_r", 32))
    lora_alpha = int(train_report.get("lora_alpha", 64))
    lora_dropout = float(train_report.get("lora_dropout", 0.05))
    lora_targets = train_report.get("lora_targets")
    n_registers = int(train_report.get("n_registers", 0))

    selected: dict[str, Any] | None = None
    if selected_path is not None:
        with Path(selected_path).open("r", encoding="utf-8") as f:
            selected = json.load(f)
        if not isinstance(selected, dict) or "checkpoint" not in selected or "calibrator" not in selected:
            raise ValueError(f"invalid selected_candidate.json: {selected_path}")
        trainable_path = Path(selected["checkpoint"])
        if not trainable_path.exists():
            raise FileNotFoundError(f"selected checkpoint missing: {trainable_path}")
        print(f"[export] using selected candidate: {selected.get('candidate', '?')} from {trainable_path.name}")
    else:
        if not allow_unselected:
            raise RuntimeError(
                "Refusing to export without selected_candidate.json. Run "
                "scripts/sweep_resolutions.sh <run_dir> first so the sweep picks a "
                "calibrated checkpoint + resolution winner. To bypass for testing only, "
                "pass --allow-unselected (or set ALLOW_UNSELECTED_EXPORT=1 in the launcher)."
            )
        trainable_path = _resolve_path(train_report.get("best_ckpt", ""), train_report_path)
        if not trainable_path.exists():
            raise FileNotFoundError(f"missing best_lora.safetensors: {trainable_path}")
        print(f"[export] WARNING: --allow-unselected -> falling back to best_ckpt: {trainable_path.name}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    peft_backbone = _build_peft_backbone(model_id, lora_r, lora_alpha, lora_dropout, lora_targets)

    raw_state = load_file(str(trainable_path))
    backbone_state, head_state = _split_state(raw_state)

    # Fail loud if either side has LoRA-specific keys that didn't match.
    # Missing LoRA-target keys means a target_modules mismatch; silently exporting
    # a partially-loaded model is a paid-rental disaster.
    missing, unexpected = peft_backbone.load_state_dict(backbone_state, strict=False)
    lora_unexpected = [k for k in unexpected if "lora" in k.lower()]
    if lora_unexpected:
        raise RuntimeError(f"unexpected LoRA keys not loaded: {lora_unexpected[:5]}")
    lora_missing = [k for k in missing if "lora" in k.lower()]
    if lora_missing:
        raise RuntimeError(
            f"missing LoRA keys at load time (target_modules mismatch?): "
            f"{len(lora_missing)} keys, first 5: {lora_missing[:5]}"
        )
    # Verify the checkpoint actually held LoRA weight tensors (not just an empty file).
    n_lora_in_state = sum(1 for k in backbone_state if "lora" in k.lower())
    if n_lora_in_state == 0:
        raise RuntimeError(
            f"checkpoint contains no LoRA tensors: {trainable_path}. "
            f"Was this saved by save_lora_checkpoint after PEFT was applied?"
        )

    snapshot = _ensure_snapshot(model_id, revision, local_files_only)
    spec = _inspect_snapshot(snapshot)
    if n_registers and n_registers != spec["num_register_tokens"]:
        raise ValueError(
            f"register-token mismatch: train_report={n_registers}, snapshot={spec['num_register_tokens']}"
        )
    n_registers = spec["num_register_tokens"]

    head = MACHead(hidden_size=spec["hidden_size"], n_registers=n_registers, dropout=0.0).eval()
    head_missing, head_unexpected = head.load_state_dict(head_state, strict=False)
    if head_unexpected:
        raise RuntimeError(f"unexpected head keys: {head_unexpected}")
    if head_missing:
        raise RuntimeError(f"missing head keys: {head_missing}")

    peft_backbone.eval()
    merged = peft_backbone.merge_and_unload(safe_merge=True)
    merged.eval()

    config_dst = output_dir / "config.json"
    preproc_dst = output_dir / "preprocessor_config.json"
    shutil.copy2(snapshot / "config.json", config_dst)
    shutil.copy2(snapshot / "preprocessor_config.json", preproc_dst)

    backbone_path = output_dir / "backbone.safetensors"
    _save_merged_backbone(merged, backbone_path)

    trainable_out = output_dir / "trainable_params.safetensors"
    _save_head(head, trainable_out)

    model_py = output_dir / "model.py"
    model_py.write_text(LORA_MAC_MODEL_PY, encoding="utf-8")

    if selected is not None:
        sel_cal = selected.get("calibrator") or {}
        cal = {
            "temperature": float(sel_cal.get("temperature", 1.0)),
            "bias": [float(v) for v in sel_cal.get("bias", [0.0, 0.0])],
            "alpha": float(sel_cal.get("alpha", 0.0)),
            "resolution": int(selected.get("resolution", train_report.get("eval_resolution", 384))),
            "source": "selected_candidate.json",
        }
    else:
        cal = _calibration_from_report(train_report)
        cal["source"] = "train_report.history[*].locked_eval"
    is_identity = (
        abs(cal["temperature"] - 1.0) < 1e-6
        and abs(cal["bias"][0]) < 1e-9 and abs(cal["bias"][1]) < 1e-9
        and abs(cal["alpha"]) < 1e-9
    )
    if is_identity:
        print(
            "[export] WARNING: shipping with IDENTITY calibration (T=1, bias=0, alpha=0). "
            "Run scripts/sweep_resolutions.sh first and pass --selected selected_candidate.json."
        )
    image_size = int(cal["resolution"])
    config_doc = {
        "name": output_dir.name,
        "version": "0.1.0",
        "modality": "image",
        "dtype": "bfloat16",
        "preprocessing": {
            "resize": [image_size, image_size],
            "resize_strategy": "squish",
            "normalize": {"mean": spec["image_mean"], "std": spec["image_std"]},
        },
        "model": {
            "num_classes": 2,
            "weights_file": "trainable_params.safetensors",
            "image_size": image_size,
            "image_mean": spec["image_mean"],
            "image_std": spec["image_std"],
            "backbone_file": "backbone.safetensors",
            "head_mode": "mac",
            "tuning_mode": "lora_merged",
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_use_rslora": True,
            "n_registers": n_registers,
            "calibrator_mode": "embedded_forward",
            "calibrator_convention": "post_scale_bias_alpha",
            "calibrator_temperature": cal["temperature"],
            "calibrator_bias": cal["bias"],
            "calibrator_alpha": cal["alpha"],
        },
    }
    config_yaml = output_dir / "model_config.yaml"
    config_yaml.write_text(yaml.safe_dump(config_doc, sort_keys=False), encoding="utf-8")

    # Load val rows for the strong parity check (real images at the chosen resolution).
    val_df = None
    manifest_str = train_report.get("manifest_path")
    if isinstance(manifest_str, str) and manifest_str:
        manifest_p = _resolve_path(manifest_str, train_report_path)
        if manifest_p.exists():
            try:
                df_full = pd.read_parquet(manifest_p)
                val_df = df_full[df_full["split"] == "val"].copy().reset_index(drop=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[export] WARNING: could not load val_df for parity: {exc}")

    parity = _parity_check(
        package_dir=output_dir,
        peft_backbone=merged,
        peft_head=head,
        image_size=image_size,
        image_mean=spec["image_mean"],
        image_std=spec["image_std"],
        calibrator_temperature=cal["temperature"],
        calibrator_bias=cal["bias"],
        calibrator_alpha=cal["alpha"],
        n_registers=n_registers,
        val_df=val_df,
    )
    if parity["status"] != "pass":
        raise RuntimeError(f"parity check failed: {parity}")
    print(
        f"[export] parity: max_abs={parity['max_abs_diff']:.2e}  "
        f"min_agree={parity['min_prediction_agreement']:.4f}  "
        f"subtests={parity['n_subtests']} (real={parity['real_images_used']})"
    )

    report = {
        "status": "pass",
        "stage": "F.2 LoRA-merged export",
        "train_report": str(train_report_path),
        "train_report_sha256": sha256_file(train_report_path),
        "model_id": model_id,
        "snapshot_dir": str(snapshot),
        "output_dir": str(output_dir),
        "lora": {
            "r": lora_r,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "use_rslora": True,
            "targets": lora_targets,
            "merged_safe_merge": True,
        },
        "head": {"mode": "mac", "hidden_size": spec["hidden_size"], "n_registers": n_registers},
        "calibration": cal,
        "files": {
            "config.json": str(config_dst),
            "preprocessor_config.json": str(preproc_dst),
            "backbone.safetensors": str(backbone_path),
            "trainable_params.safetensors": str(trainable_out),
            "model.py": str(model_py),
            "model_config.yaml": str(config_yaml),
        },
        "sha256": {
            "config.json": sha256_file(config_dst),
            "preprocessor_config.json": sha256_file(preproc_dst),
            "backbone.safetensors": sha256_file(backbone_path),
            "trainable_params.safetensors": sha256_file(trainable_out),
            "model.py": sha256_file(model_py),
            "model_config.yaml": sha256_file(config_yaml),
        },
        "package_size_bytes_unzipped": sum(p.stat().st_size for p in output_dir.iterdir() if p.is_file()),
        "parity": parity,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Export an F.2 LoRA-merged DINOv3-L MAC package.")
    parser.add_argument("--train-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--selected", type=Path, default=None,
                        help="Path to selected_candidate.json from sweep_resolutions --all-candidates. "
                             "When provided, exports the chosen checkpoint with that resolution + T/bias/alpha.")
    parser.add_argument("--allow-unselected", action="store_true",
                        help="Bypass the selected_candidate.json requirement and fall back to best_ckpt "
                             "+ train_report calibration (usually identity). For testing only — never "
                             "for a paid rental's final shipping export.")
    args = parser.parse_args()
    rep = export_lora_merged_package(
        train_report_path=args.train_report,
        output_dir=args.output_dir,
        revision=args.revision,
        local_files_only=not args.allow_download,
        selected_path=args.selected,
        allow_unselected=args.allow_unselected,
    )
    if args.report:
        write_json(args.report, rep)
    print(
        f"exported LoRA-merged package: {args.output_dir} "
        f"(parity max_abs_diff={rep['parity']['max_abs_diff']:.2e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
