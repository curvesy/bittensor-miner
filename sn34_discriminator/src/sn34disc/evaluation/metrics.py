from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


EPS = 1e-7


@dataclass(frozen=True)
class BinaryMetrics:
    total: int
    accuracy: float
    balanced_accuracy: float
    mcc: float
    brier: float
    binary_cross_entropy: float
    sn34_score: float
    ece: float
    real_fpr: float | None
    synthetic_fnr: float | None
    semisynthetic_fnr: float | None
    tp: int
    tn: int
    fp: int
    fn: int

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def positive_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim == 1:
        return probs
    if probs.shape[1] == 2:
        return probs[:, 1]
    if probs.shape[1] == 3:
        return 1.0 - probs[:, 0]
    raise ValueError(f"unsupported probability shape: {probs.shape}")


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def binary_mcc(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, int, int, int, int]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (float(((tp * tn) - (fp * fn)) / denom) if denom > 0 else 0.0, tp, tn, fp, fn)


def brier_score(y_true: np.ndarray, p_synthetic: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    p_synthetic = np.clip(np.asarray(p_synthetic, dtype=np.float64), EPS, 1.0 - EPS)
    if len(y_true) == 0:
        return 0.25
    return float(np.mean((p_synthetic - y_true) ** 2))


def binary_cross_entropy(y_true: np.ndarray, p_synthetic: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    p_synthetic = np.clip(np.asarray(p_synthetic, dtype=np.float64), EPS, 1.0 - EPS)
    if len(y_true) == 0:
        return 0.0
    return float(-np.mean(y_true * np.log(p_synthetic) + (1.0 - y_true) * np.log(1.0 - p_synthetic)))


def sn34_score(mcc: float, brier: float, alpha: float = 1.2, beta: float = 1.8) -> float:
    mcc_norm = max(0.0, min((float(mcc) + 1.0) / 2.0, 1.0)) ** alpha
    brier_norm = max(0.0, (0.25 - float(brier)) / 0.25) ** beta
    return float(max(0.0, min(math.sqrt(max(1e-12, mcc_norm * brier_norm)), 1.0)))


def reliability_table(y_true: np.ndarray, p_synthetic: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=np.int64)
    p_synthetic = np.asarray(p_synthetic, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (p_synthetic >= lo) & (p_synthetic <= hi)
        else:
            mask = (p_synthetic >= lo) & (p_synthetic < hi)
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin": idx,
                    "lower": float(lo),
                    "upper": float(hi),
                    "count": 0,
                    "confidence": 0.0,
                    "empirical_positive_rate": 0.0,
                    "abs_gap": 0.0,
                }
            )
            continue
        conf = float(p_synthetic[mask].mean())
        empirical = float(y_true[mask].mean())
        rows.append(
            {
                "bin": idx,
                "lower": float(lo),
                "upper": float(hi),
                "count": count,
                "confidence": conf,
                "empirical_positive_rate": empirical,
                "abs_gap": abs(conf - empirical),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(y_true: np.ndarray, p_synthetic: np.ndarray, n_bins: int = 15) -> float:
    table = reliability_table(y_true, p_synthetic, n_bins=n_bins)
    total = int(table["count"].sum())
    if total == 0:
        return 0.0
    return float(((table["count"] / total) * table["abs_gap"]).sum())


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    media_type: np.ndarray | None = None,
    n_bins: int = 15,
) -> BinaryMetrics:
    y_true = np.asarray(y_true, dtype=np.int64)
    p_syn = positive_probs(probs)
    y_pred = (p_syn >= 0.5).astype(np.int64)
    mcc, tp, tn, fp, fn = binary_mcc(y_true, y_pred)
    brier = brier_score(y_true, p_syn)
    pos_total = int((y_true == 1).sum())
    neg_total = int((y_true == 0).sum())
    tpr = tp / pos_total if pos_total else 0.0
    tnr = tn / neg_total if neg_total else 0.0
    real_fpr = fp / neg_total if neg_total else None
    synthetic_fnr = fn / pos_total if pos_total else None
    semisynthetic_fnr = None
    if media_type is not None:
        media_type = np.asarray(media_type)
        semi_mask = media_type == "semisynthetic"
        semi_total = int(semi_mask.sum())
        if semi_total:
            semisynthetic_fnr = float(((y_pred == 0) & semi_mask).sum() / semi_total)
    return BinaryMetrics(
        total=int(len(y_true)),
        accuracy=float((y_pred == y_true).mean()) if len(y_true) else 0.0,
        balanced_accuracy=float((tpr + tnr) / 2.0),
        mcc=mcc,
        brier=brier,
        binary_cross_entropy=binary_cross_entropy(y_true, p_syn),
        sn34_score=sn34_score(mcc, brier),
        ece=expected_calibration_error(y_true, p_syn, n_bins=n_bins),
        real_fpr=real_fpr,
        synthetic_fnr=synthetic_fnr,
        semisynthetic_fnr=semisynthetic_fnr,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )


def metrics_from_records(df: pd.DataFrame, n_bins: int = 15) -> BinaryMetrics:
    ok = df[df["status"] == "ok"].copy() if "status" in df else df.copy()
    if ok.empty:
        return compute_binary_metrics(np.array([]), np.array([]), n_bins=n_bins)
    probs = np.vstack(ok["probs"].map(lambda x: np.asarray(x, dtype=np.float64)).to_numpy())
    media = ok["media_type"].astype(str).to_numpy() if "media_type" in ok else None
    return compute_binary_metrics(ok["label"].to_numpy(dtype=np.int64), probs, media, n_bins=n_bins)
