#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RECORDS="${1:-${PROJECT_ROOT}/artifacts/benchmarks/image_20260427_015004/records.parquet}"

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

python3 -m sn34disc.evaluation.reports \
  "${RECORDS}" \
  --report "${PROJECT_ROOT}/artifacts/reports/step6_smoke_eval_report.json" \
  --reliability "${PROJECT_ROOT}/artifacts/benchmarks/step6_smoke_reliability.parquet" \
  --failures "${PROJECT_ROOT}/artifacts/benchmarks/step6_smoke_failures.parquet"

python3 -m sn34disc.calibration.logit_calibrator \
  "${RECORDS}" \
  --output "${PROJECT_ROOT}/artifacts/calibration/step6_smoke_calibrator.safetensors" \
  --report "${PROJECT_ROOT}/artifacts/reports/step6_smoke_calibration_report.json"
