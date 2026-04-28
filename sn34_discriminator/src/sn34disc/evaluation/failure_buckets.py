from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _safe_str(value: object) -> str:
    if pd.isna(value):
        return "unknown"
    text = str(value)
    return text if text else "unknown"


def _group_summary(df: pd.DataFrame, column: str, top_k: int) -> list[dict[str, Any]]:
    if column not in df.columns:
        return []
    rows: list[dict[str, Any]] = []
    for value, group in df.groupby(column, dropna=False):
        rows.append(
            {
                column: _safe_str(value),
                "failures": int(len(group)),
                "avg_confidence": float(group["confidence"].mean()) if "confidence" in group else None,
                "max_confidence": float(group["confidence"].max()) if "confidence" in group else None,
                "avg_p_synthetic": float(group["p_synthetic"].mean()) if "p_synthetic" in group else None,
                "false_positive_real": int((group["failure_type"] == "false_positive_real").sum())
                if "failure_type" in group
                else None,
                "false_negative_synthetic": int((group["failure_type"] == "false_negative_synthetic").sum())
                if "failure_type" in group
                else None,
            }
        )
    return sorted(rows, key=lambda item: (item["failures"], item.get("max_confidence") or 0.0), reverse=True)[:top_k]


def _example_records(df: pd.DataFrame, top_k: int) -> list[dict[str, Any]]:
    columns = [
        "sample_id",
        "dataset_name",
        "media_type",
        "generator_model",
        "iso_week",
        "label",
        "predicted",
        "p_synthetic",
        "confidence",
        "failure_type",
    ]
    present = [col for col in columns if col in df.columns]
    rows: list[dict[str, Any]] = []
    for record in df[present].head(top_k).to_dict(orient="records"):
        rows.append(
            {
                str(key): (_safe_str(value) if key in {"sample_id", "dataset_name", "media_type", "generator_model", "iso_week", "failure_type"} else value)
                for key, value in record.items()
            }
        )
    return rows


def build_failure_buckets(failures_parquet: Path, report: Path, top_k: int = 20) -> dict[str, Any]:
    df = pd.read_parquet(failures_parquet)
    if df.empty:
        payload: dict[str, Any] = {
            "status": "pass_no_failures",
            "failures_parquet": str(failures_parquet),
            "failure_rows": 0,
        }
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return payload

    required = {"label", "predicted", "confidence", "failure_type"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"failure parquet is missing required columns: {missing}")

    false_positive = df[df["failure_type"] == "false_positive_real"].copy()
    false_negative = df[df["failure_type"] == "false_negative_synthetic"].copy()
    semisynthetic = df[df.get("media_type", pd.Series(index=df.index, dtype=object)) == "semisynthetic"].copy()

    payload = {
        "status": "pass",
        "failures_parquet": str(failures_parquet),
        "failure_rows": int(len(df)),
        "by_failure_type": _group_summary(df, "failure_type", top_k),
        "by_dataset": _group_summary(df, "dataset_name", top_k),
        "by_media_type": _group_summary(df, "media_type", top_k),
        "by_generator_model": _group_summary(df, "generator_model", top_k),
        "by_iso_week": _group_summary(df, "iso_week", top_k),
        "overconfident_false_positive_real": _example_records(false_positive.sort_values("confidence", ascending=False), top_k),
        "overconfident_false_negative_synthetic": _example_records(false_negative.sort_values("confidence", ascending=False), top_k),
        "semisynthetic_failures": _example_records(semisynthetic.sort_values("confidence", ascending=False), top_k),
        "next_actions": [
            "Prioritize buckets with high failure count and high confidence before tuning architecture.",
            "For false-positive real buckets, add more real replay from the same domain and lower overconfident synthetic bias.",
            "For false-negative synthetic buckets, add generator-family hard negatives and distortion variants.",
            "For semisynthetic misses, oversample hard semisynthetic data and inspect whether face-swap/FakeClue classes are underrepresented.",
        ],
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize discriminator failure buckets for the next training cycle.")
    parser.add_argument("--failures", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    payload = build_failure_buckets(args.failures, args.report, args.top_k)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
