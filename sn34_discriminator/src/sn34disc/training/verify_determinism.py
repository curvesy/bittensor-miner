from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoImageProcessor, AutoModel

from sn34disc.data.common import write_json
from sn34disc.training.determinism import configure_determinism, determinism_report
from sn34disc.training.train_frozen_probe import build_dataloader


class _LocalDinov3Probe(nn.Module):
    def __init__(self, package_dir: Path):
        super().__init__()
        config = AutoConfig.from_pretrained(str(package_dir), local_files_only=True)
        self.backbone = AutoModel.from_config(config)
        self.backbone.load_state_dict(load_file(str(package_dir / "backbone.safetensors"), device="cpu"), strict=True)
        hidden = int(config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(0.0),
            nn.Linear(hidden, 2),
        )
        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=pixel_values)
        pooled = outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else outputs.last_hidden_state[:, 0]
        return self.head(pooled)


@torch.inference_mode()
def _first_batch(
    manifest_path: Path,
    package_dir: Path,
    seed: int,
    batch_size: int,
    rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[int], list[str], dict[str, object]]:
    det_cfg = configure_determinism(seed, strict=True)
    df = pd.read_parquet(manifest_path)
    train_df = df[df["split"].astype(str).eq("train")].head(rows).copy()
    if train_df.empty:
        raise ValueError(f"no train rows in manifest: {manifest_path}")

    processor = AutoImageProcessor.from_pretrained(str(package_dir), local_files_only=True)
    loader = build_dataloader(train_df, processor, batch_size=batch_size, shuffle=True, seed=seed)
    model = _LocalDinov3Probe(package_dir).to(device).eval()
    batch = next(iter(loader))
    logits = model(batch["pixel_values"].to(device)).detach().float().cpu()
    return logits, batch["labels"].tolist(), list(batch["sample_id"]), determinism_report(det_cfg)


def verify_determinism(
    manifest_path: Path,
    package_dir: Path,
    seed: int = 34,
    batch_size: int = 8,
    rows: int = 32,
    device_name: str = "auto",
) -> dict[str, object]:
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    logits_a, labels_a, sample_ids_a, det_report = _first_batch(manifest_path, package_dir, seed, batch_size, rows, device)
    logits_b, labels_b, sample_ids_b, _ = _first_batch(manifest_path, package_dir, seed, batch_size, rows, device)

    max_logit_diff = float((logits_a - logits_b).abs().max().item())
    first_batch_labels_match = labels_a == labels_b
    first_batch_sample_ids_match = sample_ids_a == sample_ids_b
    status = "pass" if max_logit_diff == 0.0 and first_batch_labels_match and first_batch_sample_ids_match else "fail"
    return {
        "status": status,
        "manifest_path": str(manifest_path),
        "package_dir": str(package_dir),
        "seed": int(seed),
        "device": str(device),
        "batch_size": int(batch_size),
        "candidate_rows": int(rows),
        "max_logit_diff": max_logit_diff,
        "first_batch_labels_match": first_batch_labels_match,
        "first_batch_sample_ids_match": first_batch_sample_ids_match,
        "first_batch_sample_ids": sample_ids_a,
        "first_batch_labels": labels_a,
        "determinism": det_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify same-seed DataLoader order and first-batch DINO logits.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits_size_safe.parquet"),
    )
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=Path("sn34_discriminator/packages/image_detector_dinov3_b_frozen_probe"),
    )
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = verify_determinism(args.manifest, args.package_dir, args.seed, args.batch_size, args.rows, args.device)
    if args.report:
        write_json(args.report, report)
    print(
        "determinism "
        f"{report['status']}: max_logit_diff={report['max_logit_diff']} "
        f"labels_match={report['first_batch_labels_match']} "
        f"sample_ids_match={report['first_batch_sample_ids_match']}"
    )
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
