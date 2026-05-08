#!/usr/bin/env bash
# F.2 end-to-end smoke chain — proves the full train -> sweep -> selected
# export -> package preflight chain works on the rental box BEFORE you
# commit to the ~3-4 hour real F.2 run. Designed to finish in ~5-15 min.
#
# Usage:
#   bash scripts/f2_smoke_chain.sh                    # default: 1 epoch, batch=2
#   bash scripts/f2_smoke_chain.sh f2_smoke_a6000     # custom run name
#
# Env knobs:
#   EPOCHS=1              total training epochs for the smoke run
#   BATCH_SIZE=2          micro-batch size (kept tiny for speed)
#   NUM_WORKERS=0         dataloader workers (0 = main process, smallest VRAM)
#   SMOKE_RES=288,384     resolutions to sweep (smaller = faster)
#   SKIP_GASBENCH=1       set to skip the optional final GASBench debug step
#
# Hard-fails at the FIRST step that breaks. The rental box should NOT proceed
# to a paid full F.2 run if any step here fails.

set -euo pipefail

RUN_NAME="${1:-f2_smoke}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$SCRIPT_PROJECT_DIR}"
RUN_DIR="$PROJECT_DIR/runs/experiments/$RUN_NAME"
PACKAGE_DIR="$RUN_DIR/package"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-2}"
NUM_WORKERS="${NUM_WORKERS:-0}"
SMOKE_RES="${SMOKE_RES:-288,384}"

echo "======================================================================"
echo "  F.2 SMOKE CHAIN — verify -> train -> sweep -> selected export -> preflight"
echo "======================================================================"
echo "run_name     : $RUN_NAME"
echo "run_dir      : $RUN_DIR"
echo "epochs       : $EPOCHS"
echo "batch_size   : $BATCH_SIZE"
echo "num_workers  : $NUM_WORKERS"
echo "resolutions  : $SMOKE_RES"
echo "date         : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo ""

# ── 0. Preflight: verify manifest paths exist on this box ─────────────────
if [ "${SKIP_VERIFY:-0}" != "1" ]; then
    echo "----------------------------------------------------------------------"
    echo "  [0/4] VERIFY — every sampled manifest path exists on disk"
    echo "----------------------------------------------------------------------"
    SAMPLE_SIZE="${VERIFY_SAMPLE_SIZE:-200}" \
        bash "$PROJECT_DIR/scripts/verify_b29_data.sh" || {
        echo "FATAL: B.2.9 manifest verification failed — refusing to start training" >&2
        echo "       Run scripts/download_data_on_rental.sh and/or" >&2
        echo "       scripts/build_b29_manifest.sh, then retry." >&2
        exit 5
    }
fi

# ── 1. Train (1 epoch, tiny batch) ────────────────────────────────────────
echo "----------------------------------------------------------------------"
echo "  [1/4] TRAIN — 1-epoch smoke training"
echo "----------------------------------------------------------------------"
RUN_NAME="$RUN_NAME" \
OUTPUT_DIR="$RUN_DIR" \
bash "$PROJECT_DIR/scripts/train_image.sh" "$RUN_NAME" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --warmup-steps 10 \
    --swa-epochs 0 \
    "$@"

if [ ! -f "$RUN_DIR/train_report.json" ]; then
    echo "FATAL: training did not produce train_report.json" >&2
    exit 10
fi
if [ ! -f "$RUN_DIR/best_lora.safetensors" ]; then
    echo "FATAL: training did not produce best_lora.safetensors" >&2
    exit 11
fi
echo "  train_report.json    : OK"
echo "  best_lora.safetensors: OK"

# ── 2. Sweep all candidates × resolutions ─────────────────────────────────
echo ""
echo "----------------------------------------------------------------------"
echo "  [2/4] SWEEP — all candidates × {$SMOKE_RES}"
echo "----------------------------------------------------------------------"
RESOLUTIONS="$SMOKE_RES" \
BATCH_SIZE="$BATCH_SIZE" \
NUM_WORKERS="$NUM_WORKERS" \
bash "$PROJECT_DIR/scripts/sweep_resolutions.sh" "$RUN_DIR"

if [ ! -f "$RUN_DIR/selected_candidate.json" ]; then
    echo "FATAL: sweep did not produce selected_candidate.json" >&2
    exit 20
fi
echo "  selected_candidate.json : OK"
echo "  selected = $(python3 -c '
import json,sys
d=json.load(open("'"$RUN_DIR/selected_candidate.json"'"))
m=d.get("metrics_holdout",{})
print(f"cand={d[\"candidate\"]} res={d[\"resolution\"]} sn34={m.get(\"sn34_score\",0):.4f} brier={m.get(\"brier_score\",0):.4f}")
')"

# ── 3. Export with selected, run inline parity ────────────────────────────
echo ""
echo "----------------------------------------------------------------------"
echo "  [3/4] EXPORT — merge LoRA + render package + parity check"
echo "----------------------------------------------------------------------"
bash "$PROJECT_DIR/scripts/export_lora_package.sh" "$RUN_DIR" "$PACKAGE_DIR"

for required in config.json preprocessor_config.json backbone.safetensors trainable_params.safetensors model.py model_config.yaml; do
    if [ ! -f "$PACKAGE_DIR/$required" ]; then
        echo "FATAL: package missing $required" >&2
        exit 30
    fi
done
echo "  package files        : OK"

# ── 4. Package import preflight (no peft import inside model.py) ──────────
echo ""
echo "----------------------------------------------------------------------"
echo "  [4/4] PREFLIGHT — verify model.py loads cleanly without peft"
echo "----------------------------------------------------------------------"
PKG_DIR_ABS="$(cd "$PACKAGE_DIR" && pwd)"
python3 - <<EOF
import sys, importlib
# Make sure peft is not silently importable from the package's namespace.
sys.path.insert(0, "$PKG_DIR_ABS")
if "model" in sys.modules:
    del sys.modules["model"]
m = importlib.import_module("model")
mdl = m.load_model("$PKG_DIR_ABS/trainable_params.safetensors")
import torch
x = torch.randint(0, 256, (1, 3, mdl.image_size, mdl.image_size), dtype=torch.uint8)
out = mdl(x)
assert out.shape == (1, 2), f"expected (1,2), got {tuple(out.shape)}"
# Confirm peft was not imported as a side effect of model.py (sn34 contract).
if "peft" in sys.modules:
    raise SystemExit("FATAL: model.py imported peft — submission contract violated")
print(f"  package forward      : OK  logits shape={tuple(out.shape)}  peft-not-imported=OK")
EOF

echo ""
if [ "${SKIP_GASBENCH:-0}" = "1" ]; then
    echo "[5/5] GASBench debug    : SKIPPED (SKIP_GASBENCH=1)"
else
    if [ -x "$PROJECT_DIR/scripts/run_gasbench_image.sh" ] && [ -f "$PROJECT_DIR/scripts/run_gasbench_image.sh" ]; then
        echo "----------------------------------------------------------------------"
        echo "  [5/5] GASBench debug — quick package timing/correctness check"
        echo "----------------------------------------------------------------------"
        bash "$PROJECT_DIR/scripts/run_gasbench_image.sh" "$PACKAGE_DIR" --debug || {
            echo "WARNING: GASBench debug step failed (may be expected if gasbench infra not on this box)" >&2
        }
    else
        echo "[5/5] GASBench debug    : SKIPPED (run_gasbench_image.sh not found)"
    fi
fi

echo ""
echo "======================================================================"
echo "  SMOKE CHAIN PASSED"
echo "======================================================================"
echo "Train report : $RUN_DIR/train_report.json"
echo "Sweep report : $RUN_DIR/resolution_sweep.json"
echo "Selected     : $RUN_DIR/selected_candidate.json"
echo "Package      : $PACKAGE_DIR"
echo ""
echo "If the metrics in the smoke run look sane (no NaN, finite SN34/Brier),"
echo "the full F.2 rental run via scripts/train_image.sh is safe to launch."
