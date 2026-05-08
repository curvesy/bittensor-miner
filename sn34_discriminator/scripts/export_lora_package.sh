#!/usr/bin/env bash
# Export an F.2 LoRA-merged DINOv3-L MAC package + run inline parity check.
#
# Usage:
#   bash scripts/export_lora_package.sh <run_dir> [output_dir]
#
# <run_dir>   : training run directory containing train_report.json
# [output_dir]: destination package dir (default: <run_dir>/package)
#
# If <run_dir>/selected_candidate.json exists (from
# scripts/sweep_resolutions.sh), it is automatically used to pick the winning
# checkpoint + resolution + calibration. Otherwise the export falls back to
# best_ckpt + train_report calibration (often identity — UNSAFE for shipping).

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 <run_dir> [output_dir]" >&2
    exit 2
fi

RUN_DIR="$1"
OUTPUT_DIR="${2:-$RUN_DIR/package}"
TRAIN_REPORT="$RUN_DIR/train_report.json"
EXPORT_REPORT="$RUN_DIR/export_report.json"
SELECTED="$RUN_DIR/selected_candidate.json"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$SCRIPT_PROJECT_DIR}"
VENV_DIR="$PROJECT_DIR/.venv"
# shellcheck disable=SC1090
[ -f "$VENV_DIR/bin/activate" ] && source "$VENV_DIR/bin/activate"

if [ ! -f "$TRAIN_REPORT" ]; then
    echo "ERROR: train_report.json not found: $TRAIN_REPORT" >&2
    exit 1
fi

SELECTED_ARGS=()
if [ -f "$SELECTED" ]; then
    SELECTED_ARGS+=(--selected "$SELECTED")
    echo "[export] selected_candidate.json found -> using sweep winner"
else
    if [ "${ALLOW_UNSELECTED_EXPORT:-0}" = "1" ]; then
        SELECTED_ARGS+=(--allow-unselected)
        echo "[export] WARNING: $SELECTED not found, ALLOW_UNSELECTED_EXPORT=1 set." >&2
        echo "         Falling back to best_ckpt + train_report calibration (often identity)." >&2
    else
        echo "ERROR: $SELECTED not found." >&2
        echo "       Run scripts/sweep_resolutions.sh <run_dir> first so the sweep picks" >&2
        echo "       a calibrated checkpoint+resolution winner." >&2
        echo "       To bypass (NOT for shipping a paid run), re-run with:" >&2
        echo "         ALLOW_UNSELECTED_EXPORT=1 bash scripts/export_lora_package.sh ..." >&2
        exit 3
    fi
fi

echo "=== F.2 LoRA package export ==="
echo "train_report : $TRAIN_REPORT"
echo "output_dir   : $OUTPUT_DIR"
echo ""

python -m sn34disc.packaging.export_lora_merged_package \
    --train-report "$TRAIN_REPORT" \
    --output-dir   "$OUTPUT_DIR" \
    --report       "$EXPORT_REPORT" \
    "${SELECTED_ARGS[@]}"

echo ""
echo "=== Export complete ==="
echo "Package : $OUTPUT_DIR"
echo "Report  : $EXPORT_REPORT"
