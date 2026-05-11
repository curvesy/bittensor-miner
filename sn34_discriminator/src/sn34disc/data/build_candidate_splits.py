from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import manifest_hash, read_table, write_json, write_parquet
from .dedupe_images import detect_split_leakage


GAS_DATASET_NAME = "gasstation-generated-images"
GAS_WEEK_COL = "gasstation_week"


def _shuffle(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _take(df: pd.DataFrame, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Take first n rows; return (taken, remaining)."""
    return df.iloc[:n].copy(), df.iloc[n:].copy()


def _oversample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample n rows with replacement (used when pool < target)."""
    if len(df) == 0:
        return df.copy()
    return df.sample(n=n, replace=True, random_state=seed).reset_index(drop=True).copy()


def make_candidate_splits(
    df: pd.DataFrame,
    train_per_class: int = 3500,
    val_per_class: int = 750,
    cal_per_class: int = 750,
    seed: int = 34,
    gas_fraction: float = 0.0,
    holdout_week: str | None = None,
) -> pd.DataFrame:
    """Build train/val/calibration splits.

    Backwards-compatible defaults reproduce the F.1-era proportional sampling.
    Pass ``gas_fraction > 0`` to oversample ``gasstation-generated-images`` rows
    on the synthetic side until they account for that fraction of the train mix.
    Pass ``holdout_week`` (e.g. ``"2026W19"``) to reserve the freshest GAS-Station
    week as calibration-only, so the calibrator is fit on a week the model was
    never trained on.
    """
    if gas_fraction < 0 or gas_fraction > 1:
        raise ValueError(f"gas_fraction must be in [0, 1], got {gas_fraction}")

    parts: list[pd.DataFrame] = []
    for label in [0, 1]:
        group = df[df["label"] == label].copy()
        use_gas_path = (
            label == 1
            and gas_fraction > 0
            and GAS_DATASET_NAME in set(group["dataset"].astype(str).unique())
        )
        if not use_gas_path:
            needed = train_per_class + val_per_class + cal_per_class
            if len(group) < needed:
                raise ValueError(
                    f"candidate split label {label} needs {needed} rows, found {len(group)}"
                )
            group = _shuffle(group, seed).head(needed)
            train, rest = _take(group, train_per_class)
            val, cal = _take(rest, val_per_class)
            cal = cal.iloc[:cal_per_class].copy()
            train["split"] = "train"
            val["split"] = "val"
            cal["split"] = "calibration"
            parts.extend([train, val, cal])
            continue

        # Synthetic class WITH GAS oversampling.
        is_gas = group["dataset"].astype(str) == GAS_DATASET_NAME
        if holdout_week and GAS_WEEK_COL in group.columns:
            is_holdout = group[GAS_WEEK_COL].astype(str) == str(holdout_week)
        else:
            is_holdout = pd.Series(False, index=group.index)

        gas_holdout = _shuffle(group[is_gas & is_holdout], seed)
        gas_train_pool = _shuffle(group[is_gas & ~is_holdout], seed)
        non_gas_pool = _shuffle(group[~is_gas], seed)

        n_gas_train = int(round(train_per_class * gas_fraction))
        n_non_gas_train = train_per_class - n_gas_train

        if n_gas_train > 0 and len(gas_train_pool) == 0:
            available_weeks = (
                sorted(str(x) for x in group.loc[is_gas, GAS_WEEK_COL].dropna().unique())
                if GAS_WEEK_COL in group.columns
                else []
            )
            raise ValueError(
                "gas_fraction requested GAS train rows, but the non-holdout GAS train pool is empty. "
                f"target_gas_train={n_gas_train}, holdout_week={holdout_week!r}, "
                f"available_gas_rows={int(is_gas.sum())}, available_gas_weeks={available_weeks}. "
                "Download non-holdout GAS weeks or use --no-holdout / a holdout week that exists with enough other weeks."
            )

        if len(non_gas_pool) < n_non_gas_train + val_per_class + cal_per_class:
            raise ValueError(
                f"non-GAS synthetic pool has {len(non_gas_pool)} rows; needs "
                f"{n_non_gas_train + val_per_class + cal_per_class} for train+val+cal"
            )

        if len(gas_train_pool) >= n_gas_train:
            gas_train, gas_leftover = _take(gas_train_pool, n_gas_train)
        else:
            gas_train = _oversample(gas_train_pool, n_gas_train, seed)
            gas_leftover = gas_train_pool.iloc[0:0].copy()

        non_gas_train, non_gas_rest = _take(non_gas_pool, n_non_gas_train)

        train = pd.concat([gas_train, non_gas_train], ignore_index=True)
        train["split"] = "train"

        val_pool = _shuffle(pd.concat([non_gas_rest, gas_leftover], ignore_index=True), seed)
        val, val_rest = _take(val_pool, val_per_class)
        val["split"] = "val"

        if len(gas_holdout) >= cal_per_class:
            cal, _gas_holdout_rest = _take(gas_holdout, cal_per_class)
        elif len(gas_holdout) > 0:
            extra_needed = cal_per_class - len(gas_holdout)
            cal_filler, _ = _take(val_rest, extra_needed)
            cal = pd.concat([gas_holdout, cal_filler], ignore_index=True)
        else:
            cal, _ = _take(val_rest, cal_per_class)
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
    parser.add_argument(
        "--gas-fraction",
        type=float,
        default=0.0,
        help="Target fraction of GAS-Station rows in the synthetic train mix (e.g. 0.30).",
    )
    parser.add_argument(
        "--holdout-week",
        type=str,
        default=None,
        help="GAS-Station week (e.g. 2026W19) to reserve for calibration only.",
    )
    args = parser.parse_args()
    df = read_table(args.manifest)
    split_df = make_candidate_splits(
        df,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        cal_per_class=args.cal_per_class,
        seed=args.seed,
        gas_fraction=args.gas_fraction,
        holdout_week=args.holdout_week,
    )
    leaks = split_leakage_report(split_df)
    status = "pass" if all(item["status"] == "pass" for item in leaks) else "fail"
    write_parquet(split_df, args.output)
    bad_size_rows = None
    max_pixel_count = None
    if "pixel_count" in split_df.columns:
        bad_size_rows = int((split_df["pixel_count"].isna() | (split_df["pixel_count"] > 50_000_000)).sum())
        max_pixel_count = int(split_df["pixel_count"].max()) if len(split_df) else 0

    gas_mix = {}
    if args.gas_fraction > 0:
        gas_train = split_df[
            (split_df["split"] == "train")
            & (split_df["label"] == 1)
            & (split_df["dataset"].astype(str) == GAS_DATASET_NAME)
        ]
        synth_train = split_df[(split_df["split"] == "train") & (split_df["label"] == 1)]
        gas_mix = {
            "target_gas_fraction": args.gas_fraction,
            "actual_gas_fraction": (len(gas_train) / max(len(synth_train), 1)),
            "gas_train_rows": int(len(gas_train)),
            "synth_train_rows": int(len(synth_train)),
        }
    holdout_summary = {}
    if args.holdout_week and GAS_WEEK_COL in split_df.columns:
        cal_holdout = split_df[
            (split_df["split"] == "calibration")
            & (split_df[GAS_WEEK_COL].astype(str) == str(args.holdout_week))
        ]
        train_holdout = split_df[
            (split_df["split"] == "train")
            & (split_df[GAS_WEEK_COL].astype(str) == str(args.holdout_week))
        ]
        holdout_summary = {
            "holdout_week": args.holdout_week,
            "cal_rows_from_holdout_week": int(len(cal_holdout)),
            "train_rows_from_holdout_week_should_be_zero": int(len(train_holdout)),
        }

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
        "gas_mix": gas_mix,
        "holdout_week_summary": holdout_summary,
    }
    write_json(args.summary, summary)
    print(f"candidate splits {status}: {args.output}")
    return 0 if status == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
