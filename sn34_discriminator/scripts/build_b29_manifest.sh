#!/usr/bin/env bash
# Build B.2.9 rental-grade manifest from full gasbench cache state.
# Run AFTER: gasbench --full --datasets <P0+P1> has completed.
# Output: block_b29_size_safe_taxonomy.parquet  (full indexed manifest)
#         block_b29_candidate_splits.parquet    (train/val/cal split)
#         b2_validation_slices/b29/             (per-slice parquets)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/.local_data/sn34}"
CACHE_DIR="${GASBENCH_CACHE:-${DATA_DIR}/gasbench_cache}"
MANIFESTS="${PROJECT_ROOT}/artifacts/manifests"
REPORTS="${PROJECT_ROOT}/artifacts/reports"
SLICES="${PROJECT_ROOT}/artifacts/manifests/b2_validation_slices/b29"

# B.2.9 split targets: ~30K training balanced + 3K val + 3K calibration
TRAIN_PER_CLASS="${TRAIN_PER_CLASS:-15000}"
VAL_PER_CLASS="${VAL_PER_CLASS:-1500}"
CAL_PER_CLASS="${CAL_PER_CLASS:-1500}"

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
  --drop-exact-duplicates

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

echo "=== B.2.9 Step 5: candidate splits (${TRAIN_PER_CLASS}/${VAL_PER_CLASS}/${CAL_PER_CLASS} per class) ==="
python3 -m sn34disc.data.build_candidate_splits \
  "${MANIFESTS}/block_b29_size_safe_taxonomy.parquet" \
  --train-per-class "${TRAIN_PER_CLASS}" \
  --val-per-class "${VAL_PER_CLASS}" \
  --cal-per-class "${CAL_PER_CLASS}" \
  --output "${MANIFESTS}/block_b29_candidate_splits.parquet" \
  --summary "${REPORTS}/block_b29_candidate_splits.json"

echo "=== B.2.9 Step 6: validation slices ==="
mkdir -p "${SLICES}"
python3 -m sn34disc.data.build_validation_slices \
  "${MANIFESTS}/block_b29_candidate_splits.parquet" \
  --output-dir "${SLICES}" \
  --report "${REPORTS}/block_b29_validation_slices.json"

echo "=== B.2.9 done ==="
python3 -c "
import pandas as pd, json
df = pd.read_parquet('${MANIFESTS}/block_b29_size_safe_taxonomy.parquet')
print(f'full manifest rows: {len(df)}')
print('label:', df['label'].value_counts().to_dict())
print()
gdf = df[df['dataset']=='gasstation-generated-images']
print('GAS weeks:', gdf['gasstation_week'].value_counts().to_dict())
print()
print('domain:')
print(df['domain'].value_counts().to_string())
print()
split_df = pd.read_parquet('${MANIFESTS}/block_b29_candidate_splits.parquet')
print('split rows:', split_df.groupby('split').size().to_dict())
"
