#!/usr/bin/env bash
# Source this after SSH/login to restore the SN34 rental shell environment.
#
# Usage:
#   cd ~/Bit_miner/sn34_discriminator
#   source scripts/rental_env.sh
#
# This intentionally does not start training or download data. It only sets
# paths, activates the venv when present, and prints the current state.

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "ERROR: source this script; do not execute it directly:" >&2
    echo "  source scripts/rental_env.sh" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_DIR="${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export DATA_DIR="${DATA_DIR:-$HOME/sn34_data}"
export GASBENCH_CACHE="${GASBENCH_CACHE:-$DATA_DIR/gasbench_cache}"
export HF_HOME="${HF_HOME:-$DATA_DIR/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PROJECT_DIR/.venv/bin:$PATH"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.venv/bin/activate"
fi

mkdir -p "$DATA_DIR" "$GASBENCH_CACHE" "$HF_HOME" "$HF_HUB_CACHE" "$HF_XET_CACHE"

echo "SN34 rental env"
echo "  PROJECT_DIR    = $PROJECT_DIR"
echo "  DATA_DIR       = $DATA_DIR"
echo "  GASBENCH_CACHE = $GASBENCH_CACHE"
echo "  HF_HOME        = $HF_HOME"
echo "  python         = $(command -v python || true)"
echo "  uv             = $(command -v uv || echo missing)"
echo "  gasbench repo  = $(test -d "$HOME/Bit_miner/gasbench" && echo present || echo missing)"
