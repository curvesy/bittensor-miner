from __future__ import annotations

import argparse
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image

from .common import read_table, write_json, write_parquet


def _phash(path: str) -> str | None:
    try:
        with Image.open(path) as img:
            return str(imagehash.phash(img))
    except (FileNotFoundError, OSError, ValueError):
        return None


def add_dedupe_columns(df: pd.DataFrame, compute_phash: bool = True) -> pd.DataFrame:
    out = df.copy()
    out["exact_duplicate_count"] = out.groupby("sha256")["sha256"].transform("count")
    out["exact_duplicate_group"] = out["sha256"]
    if compute_phash:
        missing = out["phash"].isna() if "phash" in out else [True] * len(out)
        out.loc[missing, "phash"] = out.loc[missing, "local_path"].map(_phash)
        out["phash_duplicate_count"] = out.groupby("phash", dropna=False)["phash"].transform("count")
    else:
        if "phash" not in out:
            out["phash"] = None
        out["phash_duplicate_count"] = 0
    return out


def drop_duplicate_images(df: pd.DataFrame, drop_phash: bool = False) -> pd.DataFrame:
    out = df.copy()
    if "sha256" in out.columns:
        out = out.drop_duplicates(subset=["sha256"], keep="first")
    if drop_phash and "phash" in out.columns:
        out = out.drop_duplicates(subset=["phash"], keep="first")
    return out.reset_index(drop=True)


def detect_split_leakage(
    train_df: pd.DataFrame,
    other_df: pd.DataFrame,
    train_name: str = "train",
    other_name: str = "other",
) -> dict[str, object]:
    exact = pd.DataFrame()
    phash = pd.DataFrame()
    if "sha256" in train_df.columns and "sha256" in other_df.columns:
        exact = train_df[["sha256"]].dropna().merge(other_df[["sha256"]].dropna(), on="sha256", how="inner")
    if "phash" in train_df.columns and "phash" in other_df.columns:
        phash = train_df[["phash"]].dropna().merge(other_df[["phash"]].dropna(), on="phash", how="inner")
    exact_count = int(len(exact))
    phash_count = int(len(phash))
    return {
        "status": "pass" if exact_count == 0 and phash_count == 0 else "fail",
        "left_split": train_name,
        "right_split": other_name,
        "sha256_overlap_rows": exact_count,
        "phash_overlap_rows": phash_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute exact and perceptual image dedupe columns.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("sn34_discriminator/artifacts/manifests/tier0_gasstation_images_manifest_deduped.parquet"))
    parser.add_argument("--summary", type=Path, default=Path("sn34_discriminator/artifacts/reports/tier0_gasstation_images_dedupe.json"))
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--drop-exact-duplicates", action="store_true")
    parser.add_argument("--drop-phash-duplicates", action="store_true")
    parser.add_argument("--no-phash", action="store_true", help="Skip slow perceptual hashing; exact SHA duplicate columns only.")
    args = parser.parse_args()
    df = add_dedupe_columns(read_table(args.manifest), compute_phash=not args.no_phash)
    output_df = drop_duplicate_images(df, drop_phash=args.drop_phash_duplicates) if args.drop_exact_duplicates else df
    write_parquet(output_df, args.output)
    summary = {
        "status": "pass",
        "rows": int(len(df)),
        "output_rows": int(len(output_df)),
        "output": str(args.output),
        "exact_duplicate_rows": int((df["exact_duplicate_count"] > 1).sum()),
        "phash_duplicate_rows": int((df["phash_duplicate_count"] > 1).sum()),
        "missing_phash": int(df["phash"].isna().sum()),
        "drop_exact_duplicates": bool(args.drop_exact_duplicates),
        "drop_phash_duplicates": bool(args.drop_phash_duplicates),
    }
    if args.split_column and args.split_column in df.columns:
        leakages = []
        splits = sorted(str(x) for x in df[args.split_column].dropna().unique())
        for i, left in enumerate(splits):
            for right in splits[i + 1 :]:
                leakages.append(
                    detect_split_leakage(
                        df[df[args.split_column].astype(str) == left],
                        df[df[args.split_column].astype(str) == right],
                        left,
                        right,
                    )
                )
        summary["split_leakage"] = leakages
        summary["status"] = "pass" if all(item["status"] == "pass" for item in leakages) else "fail"
    write_json(args.summary, summary)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
