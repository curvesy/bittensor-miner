"""F.1 scalar logit-shift alpha calibration (arXiv:2602.01973).

Fits a single scalar alpha that minimizes Brier loss on a target-style
calibration split. The shift is applied as:
    z' = z_calibrated - [alpha, -alpha]

where z_calibrated = z / T + bias (existing T+bias calibration).
alpha > 0 shifts more samples toward fake (raises fake logit).
alpha < 0 shifts more samples toward real.

Usage:
    python3 -m sn34disc.calibration.logit_shift_alpha \\
        --records /path/to/gasbench_records.parquet \\
        --config /path/to/model_config.yaml \\
        --report /path/to/alpha_report.json

The records parquet must have 'probs' and 'label' columns (GASBench format).
Do NOT pass the GASBench E.2 evaluation records directly — that is leakage.
Use a separate target-style calibration split (e.g., B.2.9 calibration split
run through the model) or held-out GAS-Station samples.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from sn34disc.data.common import write_json
from sn34disc.evaluation.metrics import compute_binary_metrics, logits_to_probs


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """Convert probability array [N, 2] to logit array."""
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return np.log(p)


def fit_alpha(
    logits: np.ndarray,
    labels: np.ndarray,
    alpha_grid: tuple[float, float, int] = (-2.0, 2.0, 401),
    refine: bool = True,
) -> tuple[float, dict[str, object]]:
    """Fit scalar alpha by grid search + optional refinement.

    Args:
        logits: [N, 2] float32 array of raw (pre-shift) logits.
        labels: [N] int64 array, 0=real 1=fake.
        alpha_grid: (lo, hi, n_points) for initial grid search.
        refine: if True, do a second fine-grained search around best grid point.

    Returns:
        (best_alpha, report_dict)
    """
    lo, hi, n = alpha_grid
    alphas = np.linspace(lo, hi, n)
    best_alpha = 0.0
    best_brier = float("inf")
    best_sn34 = -float("inf")

    before = compute_binary_metrics(labels, logits_to_probs(logits)).to_dict()

    for alpha in alphas:
        shifted = logits.copy()
        shifted[:, 0] -= alpha
        shifted[:, 1] += alpha
        probs = logits_to_probs(shifted)
        p_fake = probs[:, 1]
        brier = float(np.mean((p_fake - labels.astype(float)) ** 2))
        if brier < best_brier:
            best_brier = brier
            best_alpha = float(alpha)
            best_sn34 = compute_binary_metrics(labels, probs).sn34_score

    if refine:
        step = (hi - lo) / (n - 1)
        fine_alphas = np.linspace(best_alpha - 2 * step, best_alpha + 2 * step, 201)
        for alpha in fine_alphas:
            shifted = logits.copy()
            shifted[:, 0] -= alpha
            shifted[:, 1] += alpha
            probs = logits_to_probs(shifted)
            p_fake = probs[:, 1]
            brier = float(np.mean((p_fake - labels.astype(float)) ** 2))
            if brier < best_brier:
                best_brier = brier
                best_alpha = float(alpha)
                best_sn34 = compute_binary_metrics(labels, probs).sn34_score

    # Compute after metrics
    shifted_final = logits.copy()
    shifted_final[:, 0] -= best_alpha
    shifted_final[:, 1] += best_alpha
    after = compute_binary_metrics(labels, logits_to_probs(shifted_final)).to_dict()

    status = "pass" if after["brier"] <= before["brier"] else "fail"
    report = {
        "status": status,
        "alpha": best_alpha,
        "n_samples": int(len(labels)),
        "label_balance": {
            "real": int((labels == 0).sum()),
            "fake": int((labels == 1).sum()),
        },
        "before": before,
        "after": after,
        "brier_improvement": float(before["brier"] - after["brier"]),
        "sn34_improvement": float(after["sn34_score"] - before["sn34_score"]),
    }
    return best_alpha, report


def load_records_logits_labels(records_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load probs and labels from a GASBench records.parquet."""
    import pandas as pd
    df = pd.read_parquet(records_path)
    ok = df[df["status"] == "ok"].copy() if "status" in df.columns else df.copy()
    if ok.empty:
        raise ValueError(f"no ok rows in {records_path}")
    probs = np.vstack(ok["probs"].map(lambda x: np.asarray(x, dtype=np.float64)).to_numpy())
    labels = ok["label"].to_numpy(dtype=np.int64)
    if not set(np.unique(labels)).issuperset({0, 1}):
        raise ValueError("records must contain both real (0) and fake (1) labels for meaningful alpha fit")
    logits = _probs_to_logits(probs)
    return logits, labels


def apply_alpha_to_config(config_path: Path, alpha: float) -> None:
    """Write calibrator_alpha into model_config.yaml."""
    with config_path.open("r") as f:
        cfg = yaml.safe_load(f)
    cfg["calibrator_alpha"] = round(float(alpha), 6)
    with config_path.open("w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit F.1 logit-shift alpha on a target-style calibration set.")
    parser.add_argument("--records", type=Path, required=True,
                        help="GASBench-style records.parquet with 'probs' and 'label' columns. "
                             "Must NOT be the same records used for benchmark scoring (leakage).")
    parser.add_argument("--config", type=Path, default=None,
                        help="model_config.yaml to update with fitted alpha. If omitted, just reports.")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true",
                        help="compute alpha but do not write to config.")
    args = parser.parse_args()

    logits, labels = load_records_logits_labels(args.records)
    alpha, report = fit_alpha(logits, labels)

    write_json(args.report, report)
    print(
        f"alpha={alpha:.4f}  "
        f"brier {report['before']['brier']:.4f} → {report['after']['brier']:.4f} "
        f"(Δ={report['brier_improvement']:+.4f})  "
        f"SN34 {report['before']['sn34_score']:.4f} → {report['after']['sn34_score']:.4f}  "
        f"status={report['status']}"
    )

    if args.config and not args.dry_run:
        if report["status"] == "pass":
            apply_alpha_to_config(args.config, alpha)
            print(f"updated {args.config} with calibrator_alpha={alpha:.6f}")
        else:
            print(f"WARNING: alpha fit failed (Brier did not improve). Config NOT updated.")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
