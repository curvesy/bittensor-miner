from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from .common import IMAGE_EXTENSIONS, LABEL_MAP, manifest_hash, read_json, sha256_file, write_json, write_parquet


def _load_sample_metadata(week_dir: Path) -> dict[str, Any]:
    path = week_dir / "sample_metadata.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _image_size(path: Path) -> tuple[int | None, int | None]:
    try:
        with Image.open(path) as img:
            return img.size
    except Exception:
        return None, None


def build_gasstation_image_manifest(cache_dir: Path) -> pd.DataFrame:
    dataset_dir = Path(cache_dir) / "datasets" / "gasstation-generated-images"
    if not dataset_dir.exists():
        raise FileNotFoundError(f"GAS-Station cache not found: {dataset_dir}")
    rows: list[dict[str, Any]] = []
    for week_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        info_path = week_dir / "dataset_info.json"
        info = read_json(info_path) if info_path.exists() else {}
        metadata = _load_sample_metadata(week_dir)
        samples_dir = week_dir / "samples"
        if not samples_dir.exists():
            continue
        for sample_path in sorted(samples_dir.iterdir()):
            if sample_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            meta = metadata.get(sample_path.name, {})
            media_type = str(meta.get("media_type") or info.get("media_type") or "synthetic").lower()
            width, height = _image_size(sample_path)
            rel_hf_path = meta.get("member_path")
            sample_id = f"gasstation-generated-images:{week_dir.name}:{sample_path.stem}"
            rows.append(
                {
                    "sample_id": sample_id,
                    "dataset": "gasstation-generated-images",
                    "dataset_revision": info.get("hf_resolved_revision"),
                    "split": "gasstation_debug_cache",
                    "local_path": str(sample_path),
                    "hf_path": info.get("path", "gasstation/gs-images-v3"),
                    "hf_member_path": rel_hf_path,
                    "label": LABEL_MAP[media_type],
                    "media_type": media_type,
                    "modality": "image",
                    "vertical": "general",
                    "generator_family": meta.get("model_name"),
                    "generator_model": meta.get("model_name"),
                    "generator_hotkey": meta.get("generator_hotkey"),
                    "generator_uid": meta.get("generator_uid"),
                    "gasstation_week": meta.get("iso_week") or week_dir.name,
                    "width": width,
                    "height": height,
                    "sha256": sha256_file(sample_path),
                    "phash": None,
                    "license": None,
                    "gated": None,
                    "c2pa_present": None,
                    "provenance_json_sha256": None,
                    "source_access_mode": "gasbench_cache",
                    "source_file": meta.get("source_file"),
                    "archive_filename": meta.get("archive_filename"),
                    "indexed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
    if not rows:
        raise ValueError(f"no image samples found under {dataset_dir}")
    return pd.DataFrame(rows)


def build_cached_image_manifest(cache_dir: Path, dataset_names: list[str] | None = None) -> pd.DataFrame:
    datasets_dir = Path(cache_dir) / "datasets"
    if not datasets_dir.exists():
        raise FileNotFoundError(f"cache datasets dir not found: {datasets_dir}")
    selected = set(dataset_names or [])
    rows: list[dict[str, Any]] = []
    for dataset_dir in sorted(p for p in datasets_dir.iterdir() if p.is_dir()):
        if selected and dataset_dir.name not in selected:
            continue
        if dataset_dir.name == "gasstation-generated-images":
            rows.extend(build_gasstation_image_manifest(cache_dir).to_dict("records"))
            continue
        info_path = dataset_dir / "dataset_info.json"
        info = read_json(info_path) if info_path.exists() else {}
        media_type = str(info.get("media_type", "synthetic")).lower()
        samples_dir = dataset_dir / "samples"
        if not samples_dir.exists():
            continue
        for sample_path in sorted(samples_dir.iterdir()):
            if sample_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            width, height = _image_size(sample_path)
            sample_id = f"{dataset_dir.name}:{sample_path.stem}"
            rows.append(
                {
                    "sample_id": sample_id,
                    "dataset": dataset_dir.name,
                    "dataset_revision": info.get("hf_resolved_revision"),
                    "split": "unsplit_cache",
                    "local_path": str(sample_path),
                    "hf_path": info.get("path"),
                    "hf_member_path": None,
                    "label": LABEL_MAP[media_type],
                    "media_type": media_type,
                    "modality": info.get("modality", "image"),
                    "vertical": "general",
                    "generator_family": dataset_dir.name if media_type != "real" else None,
                    "generator_model": dataset_dir.name if media_type != "real" else None,
                    "generator_hotkey": None,
                    "generator_uid": None,
                    "gasstation_week": None,
                    "width": width,
                    "height": height,
                    "sha256": sha256_file(sample_path),
                    "phash": None,
                    "license": None,
                    "gated": None,
                    "c2pa_present": None,
                    "provenance_json_sha256": None,
                    "source_access_mode": "gasbench_cache",
                    "source_file": None,
                    "archive_filename": None,
                    "indexed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
    if not rows:
        raise ValueError(f"no cached images found under {datasets_dir}")
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build local data manifest parquet.")
    parser.add_argument("--source", choices=["gasstation-images", "cached-images"], default="gasstation-images")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("sn34_discriminator/.local_data/sn34/gasbench_cache"))
    parser.add_argument("--output", type=Path, default=Path("sn34_discriminator/artifacts/manifests/tier0_gasstation_images_manifest.parquet"))
    parser.add_argument("--summary", type=Path, default=Path("sn34_discriminator/artifacts/reports/tier0_gasstation_images_manifest.json"))
    args = parser.parse_args()
    if args.source == "cached-images":
        df = build_cached_image_manifest(args.cache_dir, args.datasets)
    elif args.datasets:
        df = build_cached_image_manifest(args.cache_dir, args.datasets)
    else:
        df = build_gasstation_image_manifest(args.cache_dir)
    write_parquet(df, args.output)
    summary = {
        "status": "pass",
        "rows": int(len(df)),
        "output": str(args.output),
        "manifest_sha256": manifest_hash(args.output),
        "by_label": df.groupby("label").size().to_dict(),
        "by_media_type": df.groupby("media_type").size().to_dict(),
        "by_gasstation_week": df.groupby("gasstation_week").size().to_dict(),
        "by_generator_model": df.groupby("generator_model").size().to_dict(),
    }
    write_json(args.summary, summary)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
