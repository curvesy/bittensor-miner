#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/train/image_v1_frozen_probe.yaml}"

echo "[train] config: ${CONFIG}"
echo "[train] TODO Step 7/8: train frozen DINOv3, LoRA, or full fine-tune candidate."
echo "[train] Implementation pending. Do not run expensive training until package proof passes."

