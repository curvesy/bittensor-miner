#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

python3 -m sn34disc.models.inspect_backbone_config \
  "facebook/dinov3-vitb16-pretrain-lvd1689m" \
  --report "${PROJECT_ROOT}/artifacts/reports/dinov3_vitb16_inspect.json"

python3 -m sn34disc.training.train_frozen_probe \
  --manifest "${PROJECT_ROOT}/artifacts/manifests/proof_balanced_image_splits.parquet" \
  --model-name "facebook/dinov3-vitb16-pretrain-lvd1689m" \
  --output-dir "${PROJECT_ROOT}/runs/experiments/frozen_probe_dinov3_b" \
  --epochs 3 \
  --batch-size 16 \
  --lr 1e-3 \
  --weight-decay 1e-4
