#!/usr/bin/env bash
# Verify that the B.2.9 manifest's image paths actually resolve on this box.
# Run this AFTER build_b29_manifest.sh and BEFORE f2_smoke_chain.sh / train_image.sh.
# Hard-fails if any sampled local_path is missing — better to know now than 3
# hours into a paid F.2 run.
#
# Usage:
#   bash scripts/verify_b29_data.sh                          # default manifest
#   bash scripts/verify_b29_data.sh path/to/manifest.parquet # custom
#
# Env knobs:
#   SAMPLE_SIZE   (default: 1000 — number of paths sampled per split/label cell)
#   STRICT_FULL   (default: 0)  set to 1 to verify ALL rows, not a sample

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Activate venv if present.
if [ -f "${PROJECT_DIR}/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${PROJECT_DIR}/.venv/bin/activate"
fi
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

MANIFEST="${1:-${PROJECT_DIR}/artifacts/manifests/block_b29_balanced_splits.parquet}"
SAMPLE_SIZE="${SAMPLE_SIZE:-1000}"
STRICT_FULL="${STRICT_FULL:-0}"

echo "======================================================================"
echo "  B.2.9 manifest path verification"
echo "======================================================================"
echo "manifest    : ${MANIFEST}"
echo "sample_size : ${SAMPLE_SIZE}  (set STRICT_FULL=1 to check every row)"
echo "SN34_DATA_ROOT  : ${SN34_DATA_ROOT:-<unset>}"
echo "GASBENCH_CACHE  : ${GASBENCH_CACHE:-<unset>}"
echo "DATA_DIR        : ${DATA_DIR:-<unset>}"
echo ""

if [ ! -f "${MANIFEST}" ]; then
    echo "ERROR: manifest not found: ${MANIFEST}" >&2
    echo "Run scripts/build_b29_manifest.sh first." >&2
    exit 1
fi

MANIFEST="${MANIFEST}" SAMPLE_SIZE="${SAMPLE_SIZE}" STRICT_FULL="${STRICT_FULL}" \
    python3 - <<'PY'
import os, sys
from pathlib import Path
import pandas as pd

from sn34disc.training.train_lora import default_image_path_roots, resolve_image_path

manifest = Path(os.environ["MANIFEST"])
sample_size = int(os.environ.get("SAMPLE_SIZE", 1000))
strict_full = os.environ.get("STRICT_FULL", "0") == "1"

df = pd.read_parquet(manifest)
required_cols = {"local_path", "split", "label"}
missing_cols = required_cols - set(df.columns)
if missing_cols:
    print(f"FATAL: manifest missing columns: {sorted(missing_cols)}", file=sys.stderr)
    sys.exit(2)

roots = default_image_path_roots()
print("Resolution roots (in priority order):")
for root in roots:
    print(f"  - {root}")
print()

# Stratify the sample so every (split, label) cell is covered.
groups = df.groupby(["split", "label"], dropna=False)
checked = 0
missing: list[str] = []
report_per_cell = {}

for (split, label), cell in groups:
    if strict_full:
        sample = cell["local_path"].dropna().astype(str).tolist()
    else:
        n = min(len(cell), sample_size)
        sample = cell["local_path"].dropna().astype(str).sample(
            n=n, random_state=34, replace=False
        ).tolist()
    cell_missing: list[str] = []
    for value in sample:
        try:
            resolve_image_path(value, roots)
        except FileNotFoundError:
            cell_missing.append(value)
    report_per_cell[f"{split}:{label}"] = {
        "sampled": len(sample),
        "missing": len(cell_missing),
    }
    checked += len(sample)
    missing.extend(cell_missing[: max(0, 10 - len(missing))])

print("Per-cell status:")
for key, info in sorted(report_per_cell.items()):
    flag = "OK " if info["missing"] == 0 else "FAIL"
    print(f"  [{flag}] {key:<22}  sampled={info['sampled']:>5}  missing={info['missing']:>5}")

print()
print(f"Total checked: {checked}")
print(f"Total missing: {sum(info['missing'] for info in report_per_cell.values())}")

if missing:
    print()
    print("First missing local_path examples:")
    for m in missing[:10]:
        print(f"  - {m}")
    print()
    print("Fix options:")
    print("  - run scripts/download_data_on_rental.sh to populate the cache")
    print("  - export SN34_DATA_ROOT=<dir-containing-gasbench_cache>")
    print("  - rebuild manifest on this box with scripts/build_b29_manifest.sh")
    sys.exit(3)

print()
print("VERIFY OK — all sampled paths resolve.")
PY

echo ""
echo "Next: bash scripts/f2_smoke_chain.sh"
