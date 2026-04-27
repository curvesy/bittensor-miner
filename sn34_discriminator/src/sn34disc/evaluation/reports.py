from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sn34disc.data.common import write_json, write_parquet
from sn34disc.evaluation.metrics import metrics_from_records, positive_probs, reliability_table


def _slice_metrics(df: pd.DataFrame, group_col: str) -> list[dict[str, object]]:
    if group_col not in df.columns:
        return []
    rows: list[dict[str, object]] = []
    for value, group in df.groupby(group_col, dropna=False):
        metrics = metrics_from_records(group).to_dict()
        metrics[group_col] = str(value)
        rows.append(metrics)
    return rows


def _failure_rows(df: pd.DataFrame, top_k: int = 200) -> pd.DataFrame:
    ok = df[df["status"] == "ok"].copy() if "status" in df else df.copy()
    if ok.empty:
        return ok
    probs = np.vstack(ok["probs"].map(lambda x: np.asarray(x, dtype=np.float64)).to_numpy())
    p_syn = positive_probs(probs)
    ok["p_synthetic"] = p_syn
    ok["confidence"] = np.maximum(p_syn, 1.0 - p_syn)
    ok["failure_type"] = "correct"
    ok.loc[(ok["label"] == 0) & (ok["predicted"] == 1), "failure_type"] = "false_positive_real"
    ok.loc[(ok["label"] == 1) & (ok["predicted"] == 0), "failure_type"] = "false_negative_synthetic"
    failures = ok[ok["failure_type"] != "correct"].sort_values("confidence", ascending=False)
    return failures.head(top_k)


def build_report(records_parquet: Path, report: Path, reliability: Path, failures: Path) -> dict[str, object]:
    df = pd.read_parquet(records_parquet)
    metrics = metrics_from_records(df)
    ok = df[df["status"] == "ok"].copy() if "status" in df else df.copy()
    if ok.empty:
        rel_df = pd.DataFrame()
    else:
        probs = np.vstack(ok["probs"].map(lambda x: np.asarray(x, dtype=np.float64)).to_numpy())
        rel_df = reliability_table(ok["label"].to_numpy(dtype=np.int64), positive_probs(probs))
    fail_df = _failure_rows(df)
    write_parquet(rel_df, reliability)
    write_parquet(fail_df, failures)
    payload = {
        "status": "pass",
        "records_parquet": str(records_parquet),
        "metrics": metrics.to_dict(),
        "per_dataset": _slice_metrics(df, "dataset_name"),
        "per_media_type": _slice_metrics(df, "media_type"),
        "per_generator_model": _slice_metrics(df, "generator_model"),
        "per_gasstation_week": _slice_metrics(df, "iso_week"),
        "reliability_parquet": str(reliability),
        "failures_parquet": str(failures),
        "failure_rows": int(len(fail_df)),
    }
    write_json(report, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Build SN34 evaluation report from GASBench records.parquet.")
    parser.add_argument("records_parquet", type=Path)
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/smoke_eval_report.json"))
    parser.add_argument("--reliability", type=Path, default=Path("sn34_discriminator/artifacts/benchmarks/smoke_reliability.parquet"))
    parser.add_argument("--failures", type=Path, default=Path("sn34_discriminator/artifacts/benchmarks/smoke_failures.parquet"))
    args = parser.parse_args()
    payload = build_report(args.records_parquet, args.report, args.reliability, args.failures)
    print(f"wrote {args.report} sn34={payload['metrics']['sn34_score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
