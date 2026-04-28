from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from mlflow.tracking import MlflowClient

from sn34disc.data.common import write_json
from sn34disc.training.determinism import configure_determinism, determinism_report
from sn34disc.training.train_frozen_probe import _maybe_start_mlflow, _mlflow_end, _mlflow_log_metrics


def _artifact_paths(client: MlflowClient, run_id: str, path: str | None = None) -> list[str]:
    out: list[str] = []
    for artifact in client.list_artifacts(run_id, path):
        if artifact.is_dir:
            out.extend(_artifact_paths(client, run_id, artifact.path))
        else:
            out.append(artifact.path)
    return sorted(out)


def run_mlflow_smoke(output_dir: Path, report_path: Path, seed: int = 34) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    det_cfg = configure_determinism(seed, strict=True)
    train_report_path = output_dir / "train_report.json"
    smoke_train_report = {
        "status": "pass",
        "stage": "A.1.5",
        "seed": seed,
        "determinism": determinism_report(det_cfg),
        "best_val_sn34": 0.456,
        "history": [
            {
                "epoch": 1,
                "train_loss": 0.123,
                "train": {"sn34_score": 0.400, "brier": 0.100},
                "val": {"sn34_score": 0.456, "brier": 0.078},
                "calibration": {"sn34_score": 0.455, "brier": 0.076},
            }
        ],
    }
    write_json(train_report_path, smoke_train_report)

    params = {
        "stage": "A.1.5",
        "task": "mlflow_smoke",
        "seed": seed,
        "deterministic": True,
        "manifest_path": "smoke_no_training_manifest",
        "manifest_sha256": "smoke",
    }
    mlflow_state = _maybe_start_mlflow(True, output_dir, params)
    if mlflow_state is None:
        raise RuntimeError("MLflow did not start despite enabled=True")
    mlflow, run = mlflow_state
    run_id = run.info.run_id
    tracking_uri = mlflow.get_tracking_uri()
    try:
        _mlflow_log_metrics(
            mlflow_state,
            "train",
            {"loss": 0.123, "sn34_score": 0.400, "brier": 0.100},
            step=1,
        )
        _mlflow_log_metrics(
            mlflow_state,
            "val",
            {"sn34_score": 0.456, "brier": 0.078},
            step=1,
        )
        _mlflow_log_metrics(
            mlflow_state,
            "calibration",
            {"sn34_score": 0.455, "brier": 0.076},
            step=1,
        )
        _mlflow_end(mlflow_state, output_dir)
    except Exception:
        mlflow.end_run(status="FAILED")
        raise

    client = MlflowClient(tracking_uri=tracking_uri)
    stored = client.get_run(run_id)
    artifact_paths = _artifact_paths(client, run_id)
    expected_params = ["stage", "task", "seed", "deterministic"]
    expected_metrics = ["train_loss", "train_sn34_score", "val_sn34_score", "calibration_brier"]
    expected_artifact = "train_report.json"
    missing_params = [key for key in expected_params if key not in stored.data.params]
    missing_metrics = [key for key in expected_metrics if key not in stored.data.metrics]
    artifact_present = expected_artifact in artifact_paths
    status = "pass" if not missing_params and not missing_metrics and artifact_present else "fail"
    report = {
        "status": status,
        "mlflow_version": getattr(mlflow, "__version__", "unknown"),
        "tracking_uri": tracking_uri,
        "experiment_name": "sn34_dino_frozen_probe",
        "run_id": run_id,
        "output_dir": str(output_dir),
        "train_report_path": str(train_report_path),
        "report_path": str(report_path),
        "params_logged": stored.data.params,
        "metrics_logged": {key: float(value) for key, value in stored.data.metrics.items()},
        "artifacts_logged": artifact_paths,
        "missing_params": missing_params,
        "missing_metrics": missing_metrics,
        "train_report_artifact_present": artifact_present,
        "determinism": determinism_report(det_cfg),
        "ts_unix": int(time.time()),
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify local MLflow params, metrics, and artifact tracking.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("sn34_discriminator/runs/experiments/a1_5_mlflow_smoke"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("sn34_discriminator/artifacts/reports/a1_5_mlflow_smoke.json"),
    )
    parser.add_argument("--seed", type=int, default=34)
    args = parser.parse_args()
    report = run_mlflow_smoke(args.output_dir, args.report, seed=args.seed)
    print(f"mlflow smoke {report['status']}: run_id={report['run_id']} report={args.report}")
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
