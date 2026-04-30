from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sn34disc.data.common import manifest_hash, write_json
from sn34disc.evaluation.metrics import compute_binary_metrics


def _probs_matrix(records: pd.DataFrame) -> np.ndarray:
    values = records["probs"].tolist()
    return np.asarray(values, dtype=np.float64)


def _safe_str(value: Any, fallback: str = "unknown") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return fallback
    text = str(value)
    return text if text and text.lower() != "none" else fallback


def _metrics_for_records(df: pd.DataFrame) -> dict[str, Any]:
    labels = df["label"].to_numpy(dtype=np.int64)
    probs = _probs_matrix(df)
    media_type = df["media_type"].astype(str).to_numpy()
    metrics = compute_binary_metrics(labels, probs, media_type).to_dict()
    metrics["rows"] = int(len(df))
    metrics["label_counts"] = {str(k): int(v) for k, v in df["label"].value_counts().sort_index().to_dict().items()}
    return metrics


def _join_records_with_manifest(records: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "sample_id",
        "dataset",
        "generator_family",
        "generator_model",
        "gasstation_week",
        "vertical",
    ]
    available = [column for column in columns if column in manifest.columns]
    meta = manifest[available].drop_duplicates("sample_id")
    merged = records.merge(meta, on="sample_id", how="left")
    merged["family_key"] = [
        _safe_str(row.generator_family, fallback=_safe_str(row.generator_model, fallback=_safe_str(row.dataset)))
        for row in merged.itertuples(index=False)
    ]
    merged.loc[merged["label"].astype(int).eq(0), "family_key"] = "real"
    return merged


def run_heldout_family_eval(
    manifest: Path,
    records_parquet: Path,
    report_path: Path,
    min_positive_rows: int = 20,
) -> dict[str, Any]:
    manifest_df = pd.read_parquet(manifest)
    records = pd.read_parquet(records_parquet)
    records = _join_records_with_manifest(records, manifest_df)
    real_pool = records[records["label"].astype(int).eq(0)].copy()
    positive_pool = records[records["label"].astype(int).eq(1)].copy()
    if real_pool.empty or positive_pool.empty:
        raise ValueError("held-out-family eval requires real and positive records")

    family_reports: list[dict[str, Any]] = []
    for family, fam_df in positive_pool.groupby("family_key"):
        if len(fam_df) < min_positive_rows:
            continue
        eval_df = pd.concat([real_pool, fam_df], ignore_index=True)
        metrics = _metrics_for_records(eval_df)
        fam_probs = _probs_matrix(fam_df)
        fam_labels = fam_df["label"].to_numpy(dtype=np.int64)
        fam_pred = fam_probs.argmax(axis=1)
        family_reports.append(
            {
                "family": str(family),
                "positive_rows": int(len(fam_df)),
                "real_rows": int(len(real_pool)),
                "synthetic_or_positive_fnr": float((fam_pred != fam_labels).mean()),
                "metrics_vs_all_real": metrics,
                "datasets": {str(k): int(v) for k, v in fam_df["dataset"].value_counts().head(10).to_dict().items()},
            }
        )

    family_reports = sorted(
        family_reports,
        key=lambda item: (
            item["metrics_vs_all_real"]["sn34_score"],
            -item["synthetic_or_positive_fnr"],
            item["family"],
        ),
    )

    real_domain_reports: list[dict[str, Any]] = []
    for dataset, real_df in real_pool.groupby("dataset"):
        if len(real_df) < min_positive_rows:
            continue
        eval_df = pd.concat([real_df, positive_pool], ignore_index=True)
        metrics = _metrics_for_records(eval_df)
        real_probs = _probs_matrix(real_df)
        real_pred = real_probs.argmax(axis=1)
        real_domain_reports.append(
            {
                "dataset": str(dataset),
                "real_rows": int(len(real_df)),
                "real_fpr": float((real_pred != real_df["label"].to_numpy(dtype=np.int64)).mean()),
                "metrics_vs_all_positive": metrics,
            }
        )
    real_domain_reports = sorted(
        real_domain_reports,
        key=lambda item: (
            -item["real_fpr"],
            item["metrics_vs_all_positive"]["sn34_score"],
            item["dataset"],
        ),
    )

    worst_family = family_reports[0] if family_reports else None
    report = {
        "status": "pass",
        "mode": "approximate_held_out_family_eval_no_retraining",
        "manifest": str(manifest),
        "manifest_sha256": manifest_hash(manifest),
        "records_parquet": str(records_parquet),
        "min_positive_rows": int(min_positive_rows),
        "real_pool_rows": int(len(real_pool)),
        "positive_pool_rows": int(len(positive_pool)),
        "num_families_evaluated": int(len(family_reports)),
        "worst_family": worst_family,
        "families": family_reports,
        "real_domain_warnings": real_domain_reports,
        "notes": [
            "This is not true LOGO retraining. It evaluates the locked model by scoring one positive family against the shared real validation pool.",
            "Use this before expensive true LOGO retraining to identify obvious OOD family weaknesses.",
            "True LOGO requires retraining without each family and is deferred unless this approximate gate shows a major risk.",
        ],
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Approximate C.2.10 held-out-family evaluation from calibrated validation records.")
    parser.add_argument("--manifest", type=Path, default=Path("sn34_discriminator/artifacts/manifests/block_b2_candidate_image_splits_size_safe.parquet"))
    parser.add_argument("--records-parquet", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/heldout_family_eval_report.json"))
    parser.add_argument("--min-positive-rows", type=int, default=20)
    args = parser.parse_args()
    report = run_heldout_family_eval(
        manifest=args.manifest,
        records_parquet=args.records_parquet,
        report_path=args.report,
        min_positive_rows=args.min_positive_rows,
    )
    worst = report["worst_family"]
    if worst is None:
        print(f"heldout_family_eval {report['status']}: no family met min rows")
    else:
        print(
            "heldout_family_eval "
            f"{report['status']}: families={report['num_families_evaluated']} "
            f"worst={worst['family']} "
            f"sn34={worst['metrics_vs_all_real']['sn34_score']:.6f} "
            f"fnr={worst['synthetic_or_positive_fnr']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
