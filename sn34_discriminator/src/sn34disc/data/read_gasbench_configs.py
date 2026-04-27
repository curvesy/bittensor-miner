from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .common import LABEL_MAP, load_yaml, write_json, write_parquet


CONFIG_TO_VERTICAL = {
    "image_datasets.yaml": ("image", "general"),
    "image_human_datasets.yaml": ("image", "human"),
    "video_datasets.yaml": ("video", "general"),
    "video_human_datasets.yaml": ("video", "human"),
    "audio_datasets.yaml": ("audio", "general"),
}


def _normalise_row(row: dict[str, Any], source_file: Path, benchmark_size: int | None) -> dict[str, Any]:
    media_type = str(row.get("media_type", "")).lower()
    if media_type not in LABEL_MAP:
        raise ValueError(f"unknown media_type={media_type!r} in {source_file}: {row}")
    default_modality, vertical = CONFIG_TO_VERTICAL.get(source_file.name, (row.get("modality"), "general"))
    modality = row.get("modality") or default_modality
    return {
        "dataset": row["name"],
        "hf_path": row.get("path", ""),
        "source": row.get("source", "huggingface"),
        "modality": modality,
        "vertical": vertical,
        "media_type": media_type,
        "binary_label": LABEL_MAP[media_type],
        "source_format": row.get("source_format", ""),
        "media_per_archive": row.get("media_per_archive"),
        "archives_per_dataset": row.get("archives_per_dataset"),
        "include_paths": row.get("include_paths"),
        "exclude_paths": row.get("exclude_paths"),
        "data_columns": row.get("data_columns"),
        "filter_column": row.get("filter_column"),
        "filter_value": row.get("filter_value"),
        "notes": row.get("notes"),
        "benchmark_size": benchmark_size,
        "config_file": str(source_file),
        "access_date": datetime.now(timezone.utc).date().isoformat(),
    }


def read_configs(config_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(config_dir).glob("*_datasets.yaml")):
        data = load_yaml(path)
        benchmark_size = data.get("benchmark_size")
        datasets = data.get("datasets")
        if not isinstance(datasets, list):
            raise ValueError(f"missing datasets list in {path}")
        rows.extend(_normalise_row(row, path, benchmark_size) for row in datasets)
    if not rows:
        raise ValueError(f"no dataset configs found under {config_dir}")
    return pd.DataFrame(rows).sort_values(["modality", "vertical", "dataset"]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse GASBench dataset configs into an audit table.")
    parser.add_argument("--config-dir", type=Path, default=Path("gasbench/src/gasbench/dataset/configs"))
    parser.add_argument("--parquet", type=Path, default=Path("sn34_discriminator/artifacts/manifests/gasbench_dataset_audit.parquet"))
    parser.add_argument("--summary", type=Path, default=Path("sn34_discriminator/artifacts/reports/gasbench_dataset_audit.json"))
    args = parser.parse_args()
    df = read_configs(args.config_dir)
    write_parquet(df, args.parquet)
    summary = {
        "status": "pass",
        "rows": int(len(df)),
        "parquet": str(args.parquet),
        "by_modality": df.groupby("modality").size().to_dict(),
        "by_media_type": df.groupby("media_type").size().to_dict(),
        "by_vertical": df.groupby("vertical").size().to_dict(),
    }
    write_json(args.summary, summary)
    print(f"wrote {args.parquet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
