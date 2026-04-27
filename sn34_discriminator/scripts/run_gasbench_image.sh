#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PACKAGE_DIR="${1:-${PROJECT_ROOT}/packages/image_detector_dino_smoke}"
MODE="${2:---debug}"
shift $(( $# > 0 ? 1 : 0 ))
shift $(( $# > 0 ? 1 : 0 ))
EXTRA_ARGS=("$@")
GASBENCH_CACHE="${GASBENCH_CACHE:-${PROJECT_ROOT}/.local_data/sn34/gasbench_cache}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_ROOT}/artifacts/benchmarks}"

export PYTHONPATH="${PROJECT_ROOT}/../gasbench/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${PROJECT_ROOT}/.local_data/sn34/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"

mkdir -p "${GASBENCH_CACHE}" "${RESULTS_DIR}" "${HF_HUB_CACHE}"

python3 -m gasbench.cli run \
  --image-model "${PACKAGE_DIR}" \
  "${MODE}" \
  --cache-dir "${GASBENCH_CACHE}" \
  --results-dir "${RESULTS_DIR}" \
  "${EXTRA_ARGS[@]}"
