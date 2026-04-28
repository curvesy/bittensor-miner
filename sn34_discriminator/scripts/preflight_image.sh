#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PACKAGE_DIR="${1:-${PROJECT_ROOT}/packages/image_detector_dino_smoke}"
PACKAGE_NAME="$(basename "${PACKAGE_DIR}")"
REPORT_DIR="${PROJECT_ROOT}/artifacts/reports"
ZIP_PATH="${PROJECT_ROOT}/artifacts/packages/${PACKAGE_NAME}.zip"
GOLDEN_PATH="${PACKAGE_DIR}/golden_logits.json"

mkdir -p "${REPORT_DIR}" "${PROJECT_ROOT}/artifacts/packages"

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

python3 -m sn34disc.packaging.validate_imports \
  "${PACKAGE_DIR}/model.py" \
  --report "${REPORT_DIR}/${PACKAGE_NAME}_imports.json"

python3 -m sn34disc.packaging.test_offline_package \
  "${PACKAGE_DIR}" \
  --golden-report "${GOLDEN_PATH}" \
  $([[ -f "${GOLDEN_PATH}" ]] || printf '%s' '--update-golden') \
  --report "${REPORT_DIR}/${PACKAGE_NAME}_offline.json"

python3 -m sn34disc.packaging.check_logit_parity \
  "${PACKAGE_DIR}" \
  "${PACKAGE_DIR}" \
  --dtype fp32 \
  --tolerance 1e-4 \
  --report "${REPORT_DIR}/${PACKAGE_NAME}_parity_fp32.json"

python3 -m sn34disc.packaging.check_logit_parity \
  "${PACKAGE_DIR}" \
  "${PACKAGE_DIR}" \
  --dtype bf16 \
  --tolerance 5e-3 \
  --report "${REPORT_DIR}/${PACKAGE_NAME}_parity_bf16.json"

if [[ -n "${TRAIN_PACKAGE_PARITY_MANIFEST:-}" && -n "${TRAIN_PACKAGE_PARITY_MODEL_RUN_DIR:-}" ]]; then
  python3 -m sn34disc.packaging.validate_train_package_parity \
    --manifest "${TRAIN_PACKAGE_PARITY_MANIFEST}" \
    --package-dir "${PACKAGE_DIR}" \
    --model-run-dir "${TRAIN_PACKAGE_PARITY_MODEL_RUN_DIR}" \
    --report "${REPORT_DIR}/${PACKAGE_NAME}_train_package_parity.json" \
    --split "${TRAIN_PACKAGE_PARITY_SPLIT:-val}" \
    --num-images "${TRAIN_PACKAGE_PARITY_NUM_IMAGES:-32}" \
    --dtypes fp32 bf16
fi

python3 -m sn34disc.packaging.zip_package \
  "${PACKAGE_DIR}" \
  "${ZIP_PATH}" \
  --report "${REPORT_DIR}/${PACKAGE_NAME}_zip.json"

python3 -m sn34disc.packaging.package_manifest \
  "${PACKAGE_DIR}" \
  --zip "${ZIP_PATH}" \
  --import-report "${REPORT_DIR}/${PACKAGE_NAME}_imports.json" \
  --offline-report "${REPORT_DIR}/${PACKAGE_NAME}_offline.json" \
  --parity-report "${REPORT_DIR}/${PACKAGE_NAME}_parity_fp32.json" \
  --report "${PROJECT_ROOT}/artifacts/packages/${PACKAGE_NAME}_manifest.json"

echo "preflight passed: ${ZIP_PATH}"
