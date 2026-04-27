#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${PROJECT_ROOT}/.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

python3 -m sn34disc.data.read_gasbench_configs \
  --config-dir "${REPO_ROOT}/gasbench/src/gasbench/dataset/configs" \
  --parquet "${PROJECT_ROOT}/artifacts/manifests/gasbench_dataset_audit.parquet" \
  --summary "${PROJECT_ROOT}/artifacts/reports/gasbench_dataset_audit.json"

python3 -m sn34disc.data.build_manifest \
  --cache-dir "${PROJECT_ROOT}/.local_data/sn34/gasbench_cache" \
  --output "${PROJECT_ROOT}/artifacts/manifests/tier0_gasstation_images_manifest.parquet" \
  --summary "${PROJECT_ROOT}/artifacts/reports/tier0_gasstation_images_manifest.json"

python3 -m sn34disc.data.dedupe_images \
  "${PROJECT_ROOT}/artifacts/manifests/tier0_gasstation_images_manifest.parquet" \
  --output "${PROJECT_ROOT}/artifacts/manifests/tier0_gasstation_images_manifest_deduped.parquet" \
  --summary "${PROJECT_ROOT}/artifacts/reports/tier0_gasstation_images_dedupe.json"

python3 -m sn34disc.data.provenance_extractor \
  "${PROJECT_ROOT}/artifacts/manifests/tier0_gasstation_images_manifest_deduped.parquet" \
  --output "${PROJECT_ROOT}/artifacts/manifests/tier0_gasstation_images_manifest_provenance.parquet" \
  --summary "${PROJECT_ROOT}/artifacts/reports/tier0_gasstation_images_provenance.json"

python3 -m sn34disc.data.sample_balanced \
  "${PROJECT_ROOT}/artifacts/manifests/tier0_gasstation_images_manifest_provenance.parquet" \
  --max-rows 10000 \
  --output "${PROJECT_ROOT}/artifacts/manifests/tier0_gasstation_images_sample.parquet" \
  --summary "${PROJECT_ROOT}/artifacts/reports/tier0_gasstation_images_sample.json"
