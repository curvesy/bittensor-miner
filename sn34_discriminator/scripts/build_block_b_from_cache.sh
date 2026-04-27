#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

CACHE_DIR="${PROJECT_ROOT}/.local_data/sn34/gasbench_cache"
MANIFEST="${PROJECT_ROOT}/artifacts/manifests/block_b_cached_images_manifest.parquet"
DEDUPED="${PROJECT_ROOT}/artifacts/manifests/block_b_cached_images_manifest_deduped.parquet"

python3 -m sn34disc.data.build_manifest \
  --source cached-images \
  --cache-dir "${CACHE_DIR}" \
  --output "${MANIFEST}" \
  --summary "${PROJECT_ROOT}/artifacts/reports/block_b_cached_images_manifest.json"

python3 -m sn34disc.data.dedupe_images \
  "${MANIFEST}" \
  --output "${DEDUPED}" \
  --summary "${PROJECT_ROOT}/artifacts/reports/block_b_cached_images_dedupe.json" \
  --drop-exact-duplicates

python3 -m sn34disc.data.coverage_gate \
  "${DEDUPED}" \
  --report "${PROJECT_ROOT}/artifacts/reports/block_b_coverage_gate.json" || true

echo "block-b cache manifest built: ${DEDUPED}"
