from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from sn34disc.data.common import write_json
from sn34disc.evaluation.metrics import compute_binary_metrics, logits_to_probs


class LogitCalibrator(nn.Module):
    def __init__(self, use_bias: bool = True):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(2)) if use_bias else None

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temperature = torch.exp(self.log_temperature).clamp(0.05, 20.0)
        out = logits.float() / temperature
        if self.bias is not None:
            out = out + self.bias
        return out

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature.detach()).cpu().item())


def fit_calibrator(
    logits: np.ndarray,
    labels: np.ndarray,
    use_bias: bool = True,
    brier_weight: float = 0.05,
    max_iter: int = 100,
) -> tuple[LogitCalibrator, dict[str, object]]:
    x = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    calibrator = LogitCalibrator(use_bias=use_bias)
    unique_labels = sorted(set(int(v) for v in labels.tolist()))
    if unique_labels != [0, 1]:
        before = compute_binary_metrics(labels, logits_to_probs(logits)).to_dict()
        return calibrator, {
            "status": "skipped_insufficient_class_coverage",
            "reason": "calibration requires both real label 0 and synthetic label 1",
            "unique_labels": unique_labels,
            "use_bias": use_bias,
            "brier_weight": brier_weight,
            "temperature": calibrator.temperature,
            "bias": [0.0, 0.0],
            "before": before,
            "after": before,
        }
    optimizer = torch.optim.LBFGS(calibrator.parameters(), lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        calibrated = calibrator(x)
        ce = F.cross_entropy(calibrated, y)
        p_syn = torch.softmax(calibrated, dim=1)[:, 1]
        brier = torch.mean((p_syn - y.float()) ** 2)
        loss = ce + float(brier_weight) * brier
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        before = compute_binary_metrics(labels, logits_to_probs(logits)).to_dict()
        calibrated_logits = calibrator(x).detach().cpu().numpy()
        after = compute_binary_metrics(labels, logits_to_probs(calibrated_logits)).to_dict()
    report = {
        "status": "pass" if after["sn34_score"] >= before["sn34_score"] else "fail",
        "use_bias": use_bias,
        "brier_weight": brier_weight,
        "temperature": calibrator.temperature,
        "bias": calibrator.bias.detach().cpu().tolist() if calibrator.bias is not None else [0.0, 0.0],
        "before": before,
        "after": after,
    }
    return calibrator, report


def fit_from_records(records_parquet: Path, output_safetensors: Path, report_path: Path, use_bias: bool = True) -> dict[str, object]:
    df = pd.read_parquet(records_parquet)
    ok = df[df["status"] == "ok"].copy() if "status" in df else df.copy()
    if ok.empty:
        raise ValueError("no ok rows available for calibration")
    probs = np.vstack(ok["probs"].map(lambda x: np.asarray(x, dtype=np.float64)).to_numpy())
    logits = np.log(np.clip(probs, 1e-7, 1.0))
    labels = ok["label"].to_numpy(dtype=np.int64)
    calibrator, report = fit_calibrator(logits, labels, use_bias=use_bias)
    output_safetensors.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        "log_temperature": calibrator.log_temperature.detach().cpu().reshape(1),
        "bias": (calibrator.bias.detach().cpu() if calibrator.bias is not None else torch.zeros(2)),
    }
    save_file(tensors, str(output_safetensors))
    report["calibration_safetensors"] = str(output_safetensors)
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit post-hoc SN34 logit calibrator from records.parquet.")
    parser.add_argument("records_parquet", type=Path)
    parser.add_argument("--output", type=Path, default=Path("sn34_discriminator/artifacts/calibration/smoke_calibrator.safetensors"))
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/smoke_calibration_report.json"))
    parser.add_argument("--temperature-only", action="store_true")
    args = parser.parse_args()
    report = fit_from_records(args.records_parquet, args.output, args.report, use_bias=not args.temperature_only)
    print(f"wrote {args.report} status={report['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
