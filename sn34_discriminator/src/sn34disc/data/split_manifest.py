from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .common import read_table, write_json, write_parquet


def make_balanced_proof_splits(
    df: pd.DataFrame,
    train_per_class: int = 700,
    val_per_class: int = 150,
    cal_per_class: int = 150,
    seed: int = 34,
) -> pd.DataFrame:
    out_parts: list[pd.DataFrame] = []
    needed = train_per_class + val_per_class + cal_per_class
    for label in [0, 1]:
        group = df[df["label"] == label].copy()
        if len(group) < needed:
            raise ValueError(f"label {label} needs {needed} samples, found {len(group)}")
        group = group.sample(frac=1.0, random_state=seed).reset_index(drop=True).head(needed)
        train = group.iloc[:train_per_class].copy()
        val = group.iloc[train_per_class : train_per_class + val_per_class].copy()
        cal = group.iloc[train_per_class + val_per_class : needed].copy()
        train["split"] = "train"
        val["split"] = "val"
        cal["split"] = "calibration"
        out_parts.extend([train, val, cal])
    out = pd.concat(out_parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def leakage_report(df: pd.DataFrame) -> dict[str, object]:
    rows = []
    for key in ["sha256", "phash"]:
        if key not in df:
            continue
        dup = df.dropna(subset=[key]).groupby(key)["split"].nunique()
        leaking_keys = dup[dup > 1].index.tolist()
        rows.append({"key": key, "leaking_groups": len(leaking_keys)})
    return {
        "status": "pass" if all(row["leaking_groups"] == 0 for row in rows) else "fail",
        "checks": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create balanced train/val/calibration proof splits.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("sn34_discriminator/artifacts/manifests/proof_balanced_image_splits.parquet"))
    parser.add_argument("--summary", type=Path, default=Path("sn34_discriminator/artifacts/reports/proof_balanced_image_splits.json"))
    parser.add_argument("--train-per-class", type=int, default=700)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--cal-per-class", type=int, default=150)
    args = parser.parse_args()
    df = read_table(args.manifest)
    split_df = make_balanced_proof_splits(df, args.train_per_class, args.val_per_class, args.cal_per_class)
    write_parquet(split_df, args.output)
    leakage = leakage_report(split_df)
    summary = {
        "status": leakage["status"],
        "rows": int(len(split_df)),
        "output": str(args.output),
        "by_split_label": {
            f"{split}:{label}": int(count)
            for (split, label), count in split_df.groupby(["split", "label"]).size().to_dict().items()
        },
        "by_media_type": split_df.groupby("media_type").size().to_dict(),
        "by_dataset": split_df.groupby("dataset").size().to_dict(),
        "leakage": leakage,
    }
    write_json(args.summary, summary)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
