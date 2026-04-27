from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from .common import read_table, write_json


def _count_gas_weeks(df: pd.DataFrame) -> int:
    if "gasstation_week" not in df.columns:
        return 0
    values = df["gasstation_week"].dropna().astype(str)
    values = values[values.ne("") & values.ne("nan") & values.ne("None")]
    return int(values.nunique())


def _synthetic_families(df: pd.DataFrame) -> int:
    if "generator_family" in df.columns:
        col = "generator_family"
    elif "generator_model" in df.columns:
        col = "generator_model"
    else:
        return 0
    synth = df[df["media_type"].astype(str).eq("synthetic")]
    values = synth[col].fillna(synth.get("dataset", "")).astype(str)
    values = values[values.ne("") & values.ne("nan") & values.ne("None") & values.ne("unknown")]
    return int(values.nunique())


def coverage_report(
    df: pd.DataFrame,
    min_real: int = 5000,
    min_synthetic: int = 5000,
    min_semisynthetic: int = 1000,
    min_synthetic_families: int = 5,
    min_gas_weeks: int = 2,
) -> dict[str, Any]:
    media = df["media_type"].astype(str) if "media_type" in df.columns else pd.Series([], dtype=str)
    real = int(media.eq("real").sum())
    synthetic = int(media.eq("synthetic").sum())
    semisynthetic = int(media.eq("semisynthetic").sum())
    families = _synthetic_families(df)
    gas_weeks = _count_gas_weeks(df)
    checks = {
        "real_images": {"actual": real, "minimum": min_real, "pass": real >= min_real},
        "pure_synthetic_images": {"actual": synthetic, "minimum": min_synthetic, "pass": synthetic >= min_synthetic},
        "semisynthetic_or_hard_images": {
            "actual": semisynthetic,
            "minimum": min_semisynthetic,
            "pass": semisynthetic >= min_semisynthetic,
        },
        "synthetic_generator_families": {
            "actual": families,
            "minimum": min_synthetic_families,
            "pass": families >= min_synthetic_families,
        },
        "gasstation_weeks": {"actual": gas_weeks, "minimum": min_gas_weeks, "pass": gas_weeks >= min_gas_weeks},
    }
    by_dataset = df.groupby("dataset").size().sort_values(ascending=False).to_dict() if "dataset" in df.columns else {}
    by_media_type = df.groupby("media_type").size().to_dict() if "media_type" in df.columns else {}
    status = "pass" if all(item["pass"] for item in checks.values()) else "fail"
    return {
        "status": status,
        "allowed_use": "candidate_training" if status == "pass" else "data_build_only",
        "block_serious_training": status != "pass",
        "block_push": status != "pass",
        "rows": int(len(df)),
        "checks": checks,
        "by_media_type": {str(k): int(v) for k, v in by_media_type.items()},
        "by_dataset_top": {str(k): int(v) for k, v in list(by_dataset.items())[:30]},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Block B synthetic coverage gate.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/block_b_coverage_gate.json"))
    parser.add_argument("--min-real", type=int, default=5000)
    parser.add_argument("--min-synthetic", type=int, default=5000)
    parser.add_argument("--min-semisynthetic", type=int, default=1000)
    parser.add_argument("--min-synthetic-families", type=int, default=5)
    parser.add_argument("--min-gas-weeks", type=int, default=2)
    args = parser.parse_args()
    df = read_table(args.manifest)
    report = coverage_report(
        df,
        min_real=args.min_real,
        min_synthetic=args.min_synthetic,
        min_semisynthetic=args.min_semisynthetic,
        min_synthetic_families=args.min_synthetic_families,
        min_gas_weeks=args.min_gas_weeks,
    )
    write_json(args.report, report)
    print(f"coverage gate {report['status']}: {args.report}")
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
