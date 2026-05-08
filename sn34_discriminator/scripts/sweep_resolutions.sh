#!/usr/bin/env bash
# Post-training inference resolution sweep + per-resolution calibration.
#
# Default: sweep ALL available checkpoints (raw/ema/bema/swa) at all resolutions
# with a stratified cal/held-out split, write selected_candidate.json.
#
# Usage:
#   bash scripts/sweep_resolutions.sh <run_dir>            # sweep all candidates
#   bash scripts/sweep_resolutions.sh <run_dir> raw        # single candidate

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 <run_dir> [candidate]" >&2
    echo "  no candidate -> sweep all (raw/ema/bema/swa)" >&2
    echo "  candidate    -> raw | ema | bema | swa" >&2
    exit 2
fi

RUN_DIR="$1"
CANDIDATE="${2:-}"
TRAIN_REPORT="$RUN_DIR/train_report.json"
SWEEP_REPORT="$RUN_DIR/resolution_sweep.json"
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

echo "=== F.2 Resolution Sweep ==="
echo "train_report : $TRAIN_REPORT"
echo "report       : $SWEEP_REPORT"

if [ -z "$CANDIDATE" ]; then
    echo "selected     : $SELECTED"
    echo "mode         : all candidates"
    echo ""
    python -m sn34disc.evaluation.sweep_resolutions \
        --train-report "$TRAIN_REPORT" \
        --all-candidates \
        --resolutions  "${RESOLUTIONS:-384,448,512}" \
        --batch-size   "${BATCH_SIZE:-32}" \
        --num-workers  "${NUM_WORKERS:-4}" \
        --cal-fraction "${CAL_FRACTION:-0.5}" \
        --split-seed   "${SPLIT_SEED:-34}" \
        --report       "$SWEEP_REPORT" \
        --selected     "$SELECTED"
    echo ""
    echo "Next: bash scripts/export_lora_package.sh $RUN_DIR --selected $SELECTED"
else
    SWEEP_REPORT="$RUN_DIR/resolution_sweep_${CANDIDATE}.json"
    echo "candidate    : $CANDIDATE"
    echo ""
    python -m sn34disc.evaluation.sweep_resolutions \
        --train-report "$TRAIN_REPORT" \
        --candidate    "$CANDIDATE" \
        --resolutions  "${RESOLUTIONS:-384,448,512}" \
        --batch-size   "${BATCH_SIZE:-32}" \
        --num-workers  "${NUM_WORKERS:-4}" \
        --cal-fraction "${CAL_FRACTION:-0.5}" \
        --split-seed   "${SPLIT_SEED:-34}" \
        --report       "$SWEEP_REPORT"
fi
