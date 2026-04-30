from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sn34disc.data.common import sha256_file, write_json, write_parquet
from sn34disc.evaluation.metrics import metrics_from_records, positive_probs, reliability_table


def _load_train_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        report = json.load(f)
    if not isinstance(report, dict):
        raise ValueError(f"train report must contain a JSON object: {path}")
    return report


def _latest_locked_eval(train_report: dict[str, Any]) -> dict[str, Any]:
    history = train_report.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("train report does not contain non-empty history")
    locked = history[-1].get("locked_eval")
    if not isinstance(locked, dict):
        raise ValueError("latest train report history entry has no locked_eval object")
    return locked


def _read_records(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if df.empty:
        raise ValueError(f"records parquet is empty: {path}")
    for col in ("label", "probs"):
        if col not in df.columns:
            raise ValueError(f"records parquet missing required column {col!r}: {path}")
    return df


def _plot_reliability(table: pd.DataFrame, out_png: Path, title: str) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.plot([0.0, 1.0], [0.0, 1.0], color="black", linewidth=1.0, linestyle="--", label="perfect")
    nonempty = table[table["count"] > 0].copy()
    if not nonempty.empty:
        sizes = np.clip(nonempty["count"].to_numpy(dtype=float), 20.0, None)
        sizes = 20.0 + 180.0 * (sizes / sizes.max())
        ax.scatter(
            nonempty["confidence"],
            nonempty["empirical_positive_rate"],
            s=sizes,
            color="#1f77b4",
            alpha=0.78,
            edgecolor="white",
            linewidth=0.8,
            label="15 bins",
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Mean predicted synthetic probability")
    ax.set_ylabel("Empirical synthetic rate")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _calibrator_bounds(calibrator: dict[str, Any]) -> dict[str, Any]:
    temperature = float(calibrator["temperature"])
    bias = [float(v) for v in calibrator.get("bias", [0.0, 0.0])]
    abs_bias_max = max((abs(v) for v in bias), default=0.0)
    return {
        "temperature": temperature,
        "bias": bias,
        "temperature_in_bounds": 0.5 <= temperature <= 2.0,
        "abs_bias_max": abs_bias_max,
        "bias_in_bounds": abs_bias_max <= 1.0,
    }


def build_calibration_diagnostics(
    train_report_path: Path,
    val_records_path: Path,
    cal_records_path: Path,
    output_report: Path,
    reliability_parquet: Path,
    reliability_png: Path,
) -> dict[str, Any]:
    train_report = _load_train_report(train_report_path)
    locked_eval = _latest_locked_eval(train_report)
    calibrator = locked_eval.get("calibrator")
    if not isinstance(calibrator, dict):
        raise ValueError("locked_eval has no calibrator object")

    val_records = _read_records(val_records_path)
    cal_records = _read_records(cal_records_path)
    val_metrics_from_records = metrics_from_records(val_records).to_dict()
    cal_metrics_from_records = metrics_from_records(cal_records).to_dict()

    val_ok = val_records[val_records.get("status", "ok") == "ok"].copy() if "status" in val_records else val_records
    val_probs = np.vstack(val_ok["probs"].map(lambda x: np.asarray(x, dtype=np.float64)).to_numpy())
    reliability = reliability_table(
        val_ok["label"].to_numpy(dtype=np.int64),
        positive_probs(val_probs),
        n_bins=15,
    )
    write_parquet(reliability, reliability_parquet)
    _plot_reliability(reliability, reliability_png, "C.2.11 Reliability: locked 288+squish candidate")

    bounds = _calibrator_bounds(calibrator)
    val_before = locked_eval.get("val_before", {})
    val_after = locked_eval.get("val_after", {})
    cal_after = locked_eval.get("calibration_after", {})
    brier_improved = float(val_after.get("brier", 1.0)) <= float(val_before.get("brier", 0.0))
    ece_improved = float(val_after.get("ece", 1.0)) <= float(val_before.get("ece", 0.0))
    sn34_not_regressed = float(val_after.get("sn34_score", 0.0)) >= float(val_before.get("sn34_score", 0.0)) - 1e-6
    status = (
        "pass"
        if bounds["temperature_in_bounds"]
        and bounds["bias_in_bounds"]
        and brier_improved
        and ece_improved
        and sn34_not_regressed
        else "fail"
    )
    report = {
        "status": status,
        "stage": "C.2.11",
        "train_report": str(train_report_path),
        "train_report_sha256": sha256_file(train_report_path),
        "val_records": str(val_records_path),
        "val_records_sha256": sha256_file(val_records_path),
        "calibration_records": str(cal_records_path),
        "calibration_records_sha256": sha256_file(cal_records_path),
        "locked_config": {
            "model_name": train_report.get("model_name"),
            "resolution": locked_eval.get("resolution"),
            "resize_strategy": locked_eval.get("resize_strategy"),
            "head_mode": train_report.get("head_mode"),
            "tuning_mode": train_report.get("tuning_mode"),
            "loss_name": train_report.get("loss_name"),
            "focal_gamma": train_report.get("focal_gamma"),
            "sampler_name": train_report.get("sampler_name"),
            "dcpt": train_report.get("dcpt"),
        },
        "calibrator": {
            **bounds,
            "status": calibrator.get("status"),
            "convention": "post_scale_bias",
            "fold_formula": "W_new = W / T; b_new = b / T + bias_calib",
        },
        "validation_before_calibration": val_before,
        "validation_after_calibration": val_after,
        "calibration_after": cal_after,
        "validation_from_saved_records": val_metrics_from_records,
        "calibration_from_saved_records": cal_metrics_from_records,
        "gate_checks": {
            "brier_improved": brier_improved,
            "ece_improved": ece_improved,
            "sn34_not_regressed": sn34_not_regressed,
            "temperature_in_bounds": bounds["temperature_in_bounds"],
            "bias_in_bounds": bounds["bias_in_bounds"],
        },
        "artifacts": {
            "reliability_parquet": str(reliability_parquet),
            "reliability_png": str(reliability_png),
        },
        "notes": [
            "Temperature+bias calibrator was fitted during locked eval on the balanced calibration split.",
            "Saved records are already calibrated; raw-logit temperature-only comparison requires a rerun that stores raw logits.",
            "Fold package with the current project convention: logits / T + bias.",
        ],
    }
    write_json(output_report, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="C.2.11 calibration diagnostics for a locked candidate.")
    parser.add_argument("--train-report", type=Path, required=True)
    parser.add_argument("--val-records", type=Path, required=True)
    parser.add_argument("--calibration-records", type=Path, required=True)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("sn34_discriminator/artifacts/reports/c2_11_calibration_diagnostics.json"),
    )
    parser.add_argument(
        "--reliability-parquet",
        type=Path,
        default=Path("sn34_discriminator/artifacts/reports/c2_11_reliability.parquet"),
    )
    parser.add_argument(
        "--reliability-png",
        type=Path,
        default=Path("sn34_discriminator/artifacts/reports/c2_11_reliability.png"),
    )
    args = parser.parse_args()
    report = build_calibration_diagnostics(
        train_report_path=args.train_report,
        val_records_path=args.val_records,
        cal_records_path=args.calibration_records,
        output_report=args.report,
        reliability_parquet=args.reliability_parquet,
        reliability_png=args.reliability_png,
    )
    print(
        "c2_11_calibration_diagnostics "
        f"status={report['status']} "
        f"sn34={report['validation_after_calibration']['sn34_score']:.6f} "
        f"brier={report['validation_after_calibration']['brier']:.6f} "
        f"ece={report['validation_after_calibration']['ece']:.6f} "
        f"report={args.report}"
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
