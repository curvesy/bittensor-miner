#!/usr/bin/env bash
# Build B.2.9 rental-grade manifest from full gasbench cache state.
# Run AFTER: gasbench download has populated $GASBENCH_CACHE.
#
# 2026 defaults (winning recipe):
#   TRAIN_PER_CLASS=16000  → 32K balanced train set
#   VAL/CAL_PER_CLASS=1500 → 3K each
#   GAS_FRACTION=0.30      → GAS-Station = 30% of synthetic train mix (vs 13% in F.1)
#   HOLDOUT_WEEK=2026W19   → freshest week reserved for calibration only
#
# Override any of these via env or by editing this script.
#
# Output:
#   block_b29_size_safe_taxonomy.parquet      full indexed manifest
#   block_b29_candidate_splits.parquet        train/val/cal split with new mix
#   block_b29_balanced_splits.parquet         alias copy used by trainer/sweep/export
#   b2_validation_slices/b29/                 per-slice parquets
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/.local_data/sn34}"
CACHE_DIR="${GASBENCH_CACHE:-${DATA_DIR}/gasbench_cache}"
MANIFESTS="${PROJECT_ROOT}/artifacts/manifests"
REPORTS="${PROJECT_ROOT}/artifacts/reports"
SLICES="${PROJECT_ROOT}/artifacts/manifests/b2_validation_slices/b29"

# 2026 winning-recipe defaults (overridable via env).
TRAIN_PER_CLASS="${TRAIN_PER_CLASS:-16000}"
VAL_PER_CLASS="${VAL_PER_CLASS:-1500}"
CAL_PER_CLASS="${CAL_PER_CLASS:-1500}"
GAS_FRACTION="${GAS_FRACTION:-0.30}"
HOLDOUT_WEEK="${HOLDOUT_WEEK:-2026W19}"
SEED="${SEED:-34}"

# Optional CLI overrides (passed as long flags so a human can tweak inline).
while [ $# -gt 0 ]; do
    case "$1" in
        --train-per-class)   TRAIN_PER_CLASS="$2"; shift 2 ;;
        --val-per-class)     VAL_PER_CLASS="$2"; shift 2 ;;
        --cal-per-class)     CAL_PER_CLASS="$2"; shift 2 ;;
        --gas-fraction)      GAS_FRACTION="$2"; shift 2 ;;
        --holdout-week)      HOLDOUT_WEEK="$2"; shift 2 ;;
        --seed)              SEED="$2"; shift 2 ;;
        --no-holdout)        HOLDOUT_WEEK=""; shift ;;
        *) echo "unknown flag: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "${MANIFESTS}" "${REPORTS}" "${SLICES}"

echo "=== B.2.9 manifest build ==="
echo "cache_dir       : ${CACHE_DIR}"
echo "train_per_class : ${TRAIN_PER_CLASS}  (total train ≈ $((TRAIN_PER_CLASS * 2)))"
echo "val_per_class   : ${VAL_PER_CLASS}"
echo "cal_per_class   : ${CAL_PER_CLASS}"
echo "gas_fraction    : ${GAS_FRACTION}  (target GAS-Station share of synthetic train)"
echo "holdout_week    : ${HOLDOUT_WEEK:-<none>}"
echo "seed            : ${SEED}"
echo ""

if [ ! -d "${CACHE_DIR}" ]; then
    echo "ERROR: gasbench cache not found at ${CACHE_DIR}" >&2
    echo "       Run scripts/download_data_on_rental.sh first, or" >&2
    echo "       export GASBENCH_CACHE=<path> if your cache lives elsewhere." >&2
    exit 1
fi

echo "=== B.2.9 Step 1: raw manifest from disk ==="
python3 -m sn34disc.data.build_manifest \
  --source cached-images \
  --cache-dir "${CACHE_DIR}" \
  --output "${MANIFESTS}/block_b29_raw.parquet" \
  --summary "${REPORTS}/block_b29_raw.json"

echo "=== B.2.9 Step 2: strict deduplicate ==="
python3 -m sn34disc.data.dedupe_images \
  "${MANIFESTS}/block_b29_raw.parquet" \
  --output "${MANIFESTS}/block_b29_strict_deduped.parquet" \
  --summary "${REPORTS}/block_b29_dedupe.json" \
  --drop-exact-duplicates \
  --no-phash

echo "=== B.2.9 Step 3: size filter ==="
python3 -m sn34disc.data.image_size_filter \
  "${MANIFESTS}/block_b29_strict_deduped.parquet" \
  --output "${MANIFESTS}/block_b29_size_safe.parquet" \
  --report "${REPORTS}/block_b29_size_filter.json"

echo "=== B.2.9 Step 4: taxonomy columns ==="
python3 -m sn34disc.data.add_taxonomy \
  "${MANIFESTS}/block_b29_size_safe.parquet" \
  --output "${MANIFESTS}/block_b29_size_safe_taxonomy.parquet" \
  --summary "${REPORTS}/block_b29_taxonomy.json"

echo "=== B.2.9 Step 5: candidate splits (${TRAIN_PER_CLASS}/${VAL_PER_CLASS}/${CAL_PER_CLASS} per class, GAS=${GAS_FRACTION}, holdout=${HOLDOUT_WEEK:-<none>}) ==="
SPLITS_ARGS=(
  --train-per-class "${TRAIN_PER_CLASS}"
  --val-per-class   "${VAL_PER_CLASS}"
  --cal-per-class   "${CAL_PER_CLASS}"
  --gas-fraction    "${GAS_FRACTION}"
  --seed            "${SEED}"
  --output          "${MANIFESTS}/block_b29_candidate_splits.parquet"
  --summary         "${REPORTS}/block_b29_candidate_splits.json"
)
if [ -n "${HOLDOUT_WEEK}" ]; then
    SPLITS_ARGS+=(--holdout-week "${HOLDOUT_WEEK}")
fi

python3 -m sn34disc.data.build_candidate_splits \
  "${MANIFESTS}/block_b29_size_safe_taxonomy.parquet" \
  "${SPLITS_ARGS[@]}"

echo "=== B.2.9 Step 5b: alias to balanced_splits (trainer's default) ==="
cp -f "${MANIFESTS}/block_b29_candidate_splits.parquet" \
      "${MANIFESTS}/block_b29_balanced_splits.parquet"

echo "=== B.2.9 Step 6: validation slices ==="
python3 -m sn34disc.data.build_validation_slices \
  --split-manifest "${MANIFESTS}/block_b29_candidate_splits.parquet" \
  --output-dir "${SLICES}" \
  --report "${REPORTS}/block_b29_validation_slices.json"

echo "=== B.2.9 done ==="
python3 - <<PY
import pandas as pd, json
df = pd.read_parquet("${MANIFESTS}/block_b29_size_safe_taxonomy.parquet")
print(f"full manifest rows: {len(df)}")
print("label:", df["label"].value_counts().to_dict())
print()
gdf = df[df["dataset"]=="gasstation-generated-images"]
print("GAS weeks (full pool):", gdf["gasstation_week"].value_counts().to_dict())
print()
split_df = pd.read_parquet("${MANIFESTS}/block_b29_candidate_splits.parquet")
print("split rows:", split_df.groupby("split").size().to_dict())
print()
print("synthetic train mix top 8 datasets:")
synth_train = split_df[(split_df["split"]=="train") & (split_df["label"]==1)]
print(synth_train["dataset"].value_counts().head(8).to_string())
print()
print("calibration GAS weeks (should be ${HOLDOUT_WEEK} dominated if applied):")
cal = split_df[split_df["split"]=="calibration"]
if "gasstation_week" in cal.columns:
    print(cal["gasstation_week"].dropna().value_counts().to_dict())
PY

echo ""
echo "Manifest written: ${MANIFESTS}/block_b29_balanced_splits.parquet"
echo "Next: bash scripts/verify_b29_data.sh"
