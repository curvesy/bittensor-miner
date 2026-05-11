#!/usr/bin/env bash
# Download all image data needed for F.2 training onto the rental box.
#
# 2026 best-practice flow:
#   1. install gasbench (rent_box_setup.sh installs it separately with --no-deps)
#   2. run gasbench download --full to populate the static datasets
#   3. refresh gasstation slice to current week (default 4 weeks; enough for F.2
#      B.2.9 GAS=30% while fitting 196-300GB rental disks)
#   4. print summary
#
# Wall-clock on a typical rental box (1 Gbps+ internet):
#   --full       ~3-5 hours, ~120-140 GB written
#   gasstation   ~5-15 min, < 2 GB
#
# Usage:
#   bash scripts/download_data_on_rental.sh             # full + gasstation refresh
#   bash scripts/download_data_on_rental.sh --debug     # smoke-sized (<1 GB, ~5 min)
#   bash scripts/download_data_on_rental.sh --small     # 1 archive per dataset, ~5-10 GB
#   bash scripts/download_data_on_rental.sh --gas-only  # just refresh gasstation weeks
#
# Env knobs:
#   DATA_DIR             (default: /ephemeral/sn34_data, then /data/sn34, then ~/sn34_data)
#   GASBENCH_CACHE       (default: $DATA_DIR/gasbench_cache)
#   HF_HOME              (default: ~/sn34_hf_cache; kept off DATA_DIR so /ephemeral is data-only)
#   GAS_NUM_WEEKS        (default: 4 — enough coverage for F.2 without disk pressure)
#   GASBENCH_CONCURRENT  (default: 8; lower to 4/2 if a source rate-limits)
#   GASBENCH_SEED        (default: 34 — keeps non-gasstation sampling deterministic)
#   GASSTATION_HF_DATASET (default: gasstation/gs-images-v3; GASBench 0.6.6 may point at empty v4)
#   HF_TOKEN             (optional but recommended for any gated datasets)

set -euo pipefail

MODE="full"
case "${1:-}" in
    --debug)    MODE="debug" ;;
    --small)    MODE="small" ;;
    --gas-only) MODE="gas_only" ;;
    --full|"")  MODE="full" ;;
    *) echo "unknown mode: $1" >&2; echo "expected one of: --full --small --debug --gas-only" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Activate venv if present.
if [ -f "${PROJECT_DIR}/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${PROJECT_DIR}/.venv/bin/activate"
fi

# Where to write the large GASBench cache. Same env vars as the trainer, so
# paths line up. Prefer the large rental SSD; keep HF/model cache separate.
DEFAULT_DATA_DIR="${HOME}/sn34_data"
if mkdir -p /ephemeral/sn34_data 2>/dev/null; then
    DEFAULT_DATA_DIR="/ephemeral/sn34_data"
elif command -v sudo >/dev/null 2>&1 \
    && sudo -n mkdir -p /ephemeral/sn34_data 2>/dev/null \
    && sudo -n chown -R "$(id -u):$(id -g)" /ephemeral/sn34_data 2>/dev/null; then
    DEFAULT_DATA_DIR="/ephemeral/sn34_data"
elif mkdir -p /data/sn34 2>/dev/null; then
    DEFAULT_DATA_DIR="/data/sn34"
fi
DATA_DIR="${DATA_DIR:-${DEFAULT_DATA_DIR}}"
GASBENCH_CACHE="${GASBENCH_CACHE:-${DATA_DIR}/gasbench_cache}"
mkdir -p "${GASBENCH_CACHE}"

GAS_NUM_WEEKS="${GAS_NUM_WEEKS:-4}"
GASBENCH_CONCURRENT="${GASBENCH_CONCURRENT:-8}"
GASBENCH_SEED="${GASBENCH_SEED:-34}"
GASSTATION_HF_DATASET="${GASSTATION_HF_DATASET:-gasstation/gs-images-v3}"

# 2026 HF cache hygiene — share the cache the rent_box_setup.sh seeded, but
# keep model downloads off the data disk by default.
export HF_HOME="${HF_HOME:-${HOME}/sn34_hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_XET_CACHE="${HF_XET_CACHE:-${HF_HOME}/xet}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-0}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"

echo "======================================================================"
echo "  GASBench data download — mode=${MODE}"
echo "======================================================================"
echo "data_dir        : ${DATA_DIR}"
echo "gasbench_cache  : ${GASBENCH_CACHE}"
echo "concurrent      : ${GASBENCH_CONCURRENT}"
echo "seed            : ${GASBENCH_SEED}"
echo "gas_num_weeks   : ${GAS_NUM_WEEKS}"
echo "hf_home         : ${HF_HOME}"
echo "hf_token        : $([ -n "${HF_TOKEN:-}" ] && echo set || echo unset)"
echo ""

if ! python -m gasbench.cli --version >/dev/null 2>&1; then
    echo "ERROR: gasbench Python module/CLI not importable." >&2
    echo "Run rent_box_setup.sh first (it installs GASBench separately with --no-deps" >&2
    echo "so GASBench's pinned torchvision does not conflict with F.2 training)." >&2
    exit 3
fi

# GASBench 0.6.6 can point image gasstation at gs-images-v4, which currently
# has no parquet metadata for the downloader. The active image table is v3.
# Patch the installed YAML in the venv by default; override via env if needed.
python - <<PY
from pathlib import Path
import gasbench

target = "${GASSTATION_HF_DATASET}"
config = Path(gasbench.__file__).resolve().parent / "dataset" / "configs" / "image_datasets.yaml"
text = config.read_text()
old_lines = [line for line in text.splitlines() if "path: gasstation/gs-images-" in line]
text = text.replace("path: gasstation/gs-images-v4", f"path: {target}")
text = text.replace("path: gasstation/gs-images-v3", f"path: {target}")
config.write_text(text)
print(f"gasstation dataset config: {config}")
print(f"gasstation dataset path: {target}")
if old_lines:
    print("previous gasstation path lines:", old_lines)
PY

START_TIME="$(date +%s)"

if [ "${MODE}" != "gas_only" ]; then
    echo "----------------------------------------------------------------------"
    echo "  [1/2] gasbench download (image, ${MODE})"
    echo "----------------------------------------------------------------------"
    DOWNLOAD_ARGS=(
        download
        --modality image
        --cache-dir "${GASBENCH_CACHE}"
        --concurrent "${GASBENCH_CONCURRENT}"
        --seed "${GASBENCH_SEED}"
        --no-eviction
    )
    case "${MODE}" in
        full)  DOWNLOAD_ARGS+=(--full) ;;
        small) DOWNLOAD_ARGS+=(--small) ;;
        debug) DOWNLOAD_ARGS+=(--debug) ;;
    esac
    python -m gasbench.cli "${DOWNLOAD_ARGS[@]}"
fi

echo ""
echo "----------------------------------------------------------------------"
echo "  [2/2] gasbench gasstation refresh (last ${GAS_NUM_WEEKS} weeks)"
echo "----------------------------------------------------------------------"
python -m gasbench.cli download \
    --modality image \
    --gasstation-only \
    --num-weeks "${GAS_NUM_WEEKS}" \
    --cache-dir "${GASBENCH_CACHE}" \
    --concurrent "${GASBENCH_CONCURRENT}" \
    --no-eviction

END_TIME="$(date +%s)"
ELAPSED=$((END_TIME - START_TIME))
ELAPSED_MIN=$((ELAPSED / 60))

echo ""
echo "----------------------------------------------------------------------"
echo "  Summary"
echo "----------------------------------------------------------------------"
echo "elapsed     : ${ELAPSED_MIN} min"
echo "cache size  : $(du -sh "${GASBENCH_CACHE}" 2>/dev/null | awk '{print $1}')"
echo "gas weeks   :"
ls -1 "${GASBENCH_CACHE}/datasets/gasstation-generated-images" 2>/dev/null | grep -E "^20[0-9]{2}W[0-9]{2}$" | sort | sed 's/^/              /'
echo ""
echo "Set this in your shell so the manifest builder + trainer find the cache:"
echo "  export SN34_DATA_ROOT=\"${DATA_DIR}\""
echo "  export GASBENCH_CACHE=\"${GASBENCH_CACHE}\""
echo ""
echo "Next: bash scripts/build_b29_manifest.sh"
