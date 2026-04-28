from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError

from .common import manifest_hash, read_table, write_json, write_parquet


DEFAULT_MAX_PIXELS = 50_000_000


@dataclass(frozen=True)
class SizeProbe:
    row_index: int
    width: int | None
    height: int | None
    pixel_count: int | None
    status: str
    reason: str


def _safe_probe(row_index: int, local_path: str, max_pixels: int) -> SizeProbe:
    path = Path(local_path)
    if not path.exists():
        return SizeProbe(row_index, None, None, None, "drop", "missing_file")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                width, height = image.size
    except Image.DecompressionBombWarning:
        return SizeProbe(row_index, None, None, None, "drop", "decompression_bomb_warning")
    except Image.DecompressionBombError:
        return SizeProbe(row_index, None, None, None, "drop", "decompression_bomb_error")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return SizeProbe(row_index, None, None, None, "drop", f"unreadable_image:{type(exc).__name__}")

    pixel_count = int(width) * int(height)
    if width <= 0 or height <= 0:
        return SizeProbe(row_index, int(width), int(height), pixel_count, "drop", "invalid_dimensions")
    if pixel_count > max_pixels:
        return SizeProbe(row_index, int(width), int(height), pixel_count, "drop", "pixel_count_over_limit")
    return SizeProbe(row_index, int(width), int(height), pixel_count, "keep", "ok")


def _probe_manifest(df: pd.DataFrame, max_pixels: int, workers: int) -> list[SizeProbe]:
    if "local_path" not in df.columns:
        raise ValueError("manifest must contain local_path")
    paths = df["local_path"].astype(str).tolist()
    if workers <= 1:
        return [_safe_probe(idx, path, max_pixels) for idx, path in enumerate(paths)]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_safe_probe, range(len(paths)), paths, repeat(max_pixels)))


def _top_counts(df: pd.DataFrame, column: str, limit: int = 30) -> dict[str, int]:
    if column not in df.columns or df.empty:
        return {}
    counts = df[column].fillna("unknown").astype(str).value_counts().head(limit)
    return {str(key): int(value) for key, value in counts.to_dict().items()}


def _dropped_samples(df: pd.DataFrame, limit: int = 200) -> list[dict[str, Any]]:
    columns = [
        "sample_id",
        "dataset",
        "media_type",
        "generator_family",
        "gasstation_week",
        "width",
        "height",
        "pixel_count",
        "size_filter_reason",
        "local_path",
    ]
    available = [column for column in columns if column in df.columns]
    return df[available].head(limit).to_dict(orient="records")


def filter_manifest_by_image_size(
    manifest_path: Path,
    output_path: Path,
    report_path: Path,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    workers: int = 8,
) -> dict[str, Any]:
    df = read_table(manifest_path).reset_index(drop=True)
    probes = _probe_manifest(df, max_pixels=max_pixels, workers=workers)
    probe_df = pd.DataFrame([probe.__dict__ for probe in probes]).set_index("row_index")

    out = df.copy()
    out["width"] = probe_df["width"].reindex(out.index).astype("Int64")
    out["height"] = probe_df["height"].reindex(out.index).astype("Int64")
    out["pixel_count"] = probe_df["pixel_count"].reindex(out.index).astype("Int64")
    out["size_filter_status"] = probe_df["status"].reindex(out.index).astype(str)
    out["size_filter_reason"] = probe_df["reason"].reindex(out.index).astype(str)

    kept = out[out["size_filter_status"].eq("keep")].copy().reset_index(drop=True)
    dropped = out[~out["size_filter_status"].eq("keep")].copy().reset_index(drop=True)
    write_parquet(kept, output_path)

    over_limit_after_filter = int((kept["pixel_count"].fillna(max_pixels + 1) > max_pixels).sum())
    missing_size_after_filter = int(kept["pixel_count"].isna().sum())
    status = "pass" if over_limit_after_filter == 0 and missing_size_after_filter == 0 else "fail"
    report = {
        "status": status,
        "input_manifest": str(manifest_path),
        "input_manifest_sha256": manifest_hash(manifest_path),
        "output_manifest": str(output_path),
        "output_manifest_sha256": manifest_hash(output_path),
        "max_pixels": int(max_pixels),
        "input_rows": int(len(out)),
        "kept_rows": int(len(kept)),
        "dropped_rows": int(len(dropped)),
        "over_limit_after_filter": over_limit_after_filter,
        "missing_size_after_filter": missing_size_after_filter,
        "drop_reasons": _top_counts(dropped, "size_filter_reason"),
        "top_dropped_datasets": _top_counts(dropped, "dataset"),
        "top_dropped_media_types": _top_counts(dropped, "media_type"),
        "dropped_samples": _dropped_samples(dropped),
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a size-safe image manifest by dropping huge or unreadable images.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    report = filter_manifest_by_image_size(
        manifest_path=args.manifest,
        output_path=args.output,
        report_path=args.report,
        max_pixels=args.max_pixels,
        workers=args.workers,
    )
    print(
        "image size filter "
        f"{report['status']}: kept={report['kept_rows']} dropped={report['dropped_rows']} output={args.output}"
    )
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
