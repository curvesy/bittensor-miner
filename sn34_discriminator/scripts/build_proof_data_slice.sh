#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

python3 -m sn34disc.data.build_manifest \
  --cache-dir "${PROJECT_ROOT}/.local_data/sn34/gasbench_cache" \
  --datasets flickr30k face-swap gasstation-generated-images \
  --output "${PROJECT_ROOT}/artifacts/manifests/proof_cached_images_manifest.parquet" \
  --summary "${PROJECT_ROOT}/artifacts/reports/proof_cached_images_manifest.json"

python3 -m sn34disc.data.dedupe_images \
  "${PROJECT_ROOT}/artifacts/manifests/proof_cached_images_manifest.parquet" \
  --output "${PROJECT_ROOT}/artifacts/manifests/proof_cached_images_manifest_deduped.parquet" \
  --summary "${PROJECT_ROOT}/artifacts/reports/proof_cached_images_dedupe.json"

python3 -m sn34disc.data.split_manifest \
  "${PROJECT_ROOT}/artifacts/manifests/proof_cached_images_manifest_deduped.parquet" \
  --output "${PROJECT_ROOT}/artifacts/manifests/proof_balanced_image_splits.parquet" \
  --summary "${PROJECT_ROOT}/artifacts/reports/proof_balanced_image_splits.json"
