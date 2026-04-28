from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .common import manifest_hash, read_table, write_json, write_parquet
from .dedupe_images import detect_split_leakage


def _sample_group(group: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return group.sample(n=min(len(group), n), random_state=seed)


def make_candidate_splits(
    df: pd.DataFrame,
    train_per_class: int = 3500,
    val_per_class: int = 750,
    cal_per_class: int = 750,
    seed: int = 34,
) -> pd.DataFrame:
    needed = train_per_class + val_per_class + cal_per_class
    parts: list[pd.DataFrame] = []
    for label in [0, 1]:
        group = df[df["label"] == label].copy()
        if len(group) < needed:
            raise ValueError(f"candidate split label {label} needs {needed} rows, found {len(group)}")
        group = group.sample(frac=1.0, random_state=seed).reset_index(drop=True).head(needed)
        train = group.iloc[:train_per_class].copy()
        val = group.iloc[train_per_class : train_per_class + val_per_class].copy()
        cal = group.iloc[train_per_class + val_per_class : needed].copy()
        train["split"] = "train"
        val["split"] = "val"
        cal["split"] = "calibration"
        parts.extend([train, val, cal])
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_leakage_report(split_df: pd.DataFrame) -> list[dict[str, object]]:
    reports = []
    splits = sorted(str(x) for x in split_df["split"].dropna().unique())
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            reports.append(
                detect_split_leakage(
                    split_df[split_df["split"].astype(str) == left],
                    split_df[split_df["split"].astype(str) == right],
                    left,
                    right,
                )
            )
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Create candidate train/val/calibration image splits.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits.parquet"))
    parser.add_argument("--summary", type=Path, default=Path("sn34_discriminator/artifacts/reports/block_b_candidate_image_splits.json"))
    parser.add_argument("--train-per-class", type=int, default=3500)
    parser.add_argument("--val-per-class", type=int, default=750)
    parser.add_argument("--cal-per-class", type=int, default=750)
    parser.add_argument("--seed", type=int, default=34)
    args = parser.parse_args()
    df = read_table(args.manifest)
    split_df = make_candidate_splits(df, args.train_per_class, args.val_per_class, args.cal_per_class, args.seed)
    leaks = split_leakage_report(split_df)
    status = "pass" if all(item["status"] == "pass" for item in leaks) else "fail"
    write_parquet(split_df, args.output)
    bad_size_rows = None
    max_pixel_count = None
    if "pixel_count" in split_df.columns:
        bad_size_rows = int((split_df["pixel_count"].isna() | (split_df["pixel_count"] > 50_000_000)).sum())
        max_pixel_count = int(split_df["pixel_count"].max()) if len(split_df) else 0
    summary = {
        "status": status,
        "input_manifest": str(args.manifest),
        "input_manifest_sha256": manifest_hash(args.manifest),
        "rows": int(len(split_df)),
        "output": str(args.output),
        "output_manifest_sha256": manifest_hash(args.output),
        "bad_size_rows_over_50mp_or_missing": bad_size_rows,
        "max_pixel_count": max_pixel_count,
        "by_split_label": {
            f"{split}:{label}": int(count)
            for (split, label), count in split_df.groupby(["split", "label"]).size().to_dict().items()
        },
        "by_media_type": {str(k): int(v) for k, v in split_df.groupby("media_type").size().to_dict().items()},
        "by_dataset": {str(k): int(v) for k, v in split_df.groupby("dataset").size().to_dict().items()},
        "split_leakage": leaks,
    }
    write_json(args.summary, summary)
    print(f"candidate splits {status}: {args.output}")
    return 0 if status == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
