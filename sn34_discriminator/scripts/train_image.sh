#!/usr/bin/env bash
# sn34_discriminator/scripts/train_image.sh
#
# F.2 DINOv3-L RSLoRA fine-tuning launcher (2026 pro defaults).
# Runs after rent_box_setup.sh + rent_box_smoke.sh pass.
#
# Usage:
#   bash scripts/train_image.sh [RUN_NAME] [extra python args...]
#
# Examples:
#   bash scripts/train_image.sh                          # default F.2 hard-mode run
#   bash scripts/train_image.sh f2_r32_bs48 --batch-size 48
#   bash scripts/train_image.sh f2_r64 --lora-r 64 --lora-alpha 128
#   bash scripts/train_image.sh f2_r32 --resume
#   bash scripts/train_image.sh f2_lite --sampler none --swa-epochs 0   # opt out
#
# Defaults are F.2 hard mode (A6000 48GB profile):
#   --batch-size 32 --epochs 5 --lr 5e-5
#   --lora-r 32 --lora-alpha 64 --use-rslora (alpha/sqrt(r) scaling)
#   --sampler hard_bucket           ← family + GAS-week capped
#   --deep-sup                      ← aux heads on last DINOv3 layers
#   --swa-epochs 2                  ← EMA averaging in last 2 epochs
#   --augmentation-level l2 --dcpt-level l2
#   train resolutions: [288, 384, 448] sampled randomly per batch

set -euo pipefail

RUN_NAME="${1:-f2_dinov3l_rslora_r32}"
shift || true   # drop run_name; remaining args pass through to python

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$SCRIPT_PROJECT_DIR}"
VENV_DIR="$PROJECT_DIR/.venv"
# F.2 default = B.2.9 balanced manifest (the data that produced the GASBench jump).
# Old B.2 candidate splits are NOT acceptable for paid F.2 rentals — explicitly
# rejected below. Override with MANIFEST=... only if you know what you're doing.
MANIFEST="${MANIFEST:-$PROJECT_DIR/artifacts/manifests/block_b29_balanced_splits.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/runs/experiments/$RUN_NAME}"
REPORT_DIR="$PROJECT_DIR/artifacts/reports"

# 2026 deterministic-friendly env. CUBLAS_WORKSPACE_CONFIG must be set BEFORE
# python imports torch (PyTorch docs, torch.use_deterministic_algorithms).
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
# Cap OMP threads to avoid 64-thread storms on cloud boxes.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
# bf16 reduced-precision reduction is on by default in torch 2.x; explicit for clarity.
export NVIDIA_TF32_OVERRIDE="${NVIDIA_TF32_OVERRIDE:-1}"

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"
mkdir -p "$OUTPUT_DIR" "$REPORT_DIR"

echo "=== SN34 F.2 Training (hard mode) ==="
echo "run_name   : $RUN_NAME"
echo "manifest   : $MANIFEST"
echo "output_dir : $OUTPUT_DIR"
echo "date       : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "torch      : $(python -c 'import torch; print(torch.__version__, "cuda", torch.version.cuda)')"
echo ""
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
echo ""

if [ ! -f "$MANIFEST" ]; then
    echo "ERROR: manifest not found: $MANIFEST" >&2
    echo "F.2 expects the B.2.9 balanced split. Build it (block_b29_balanced_splits.parquet)" >&2
    echo "or set MANIFEST=<absolute path> explicitly." >&2
    exit 1
fi

# Hard-reject the legacy pre-B.2.9 manifest to prevent silently training on
# weaker data when somebody only sets MANIFEST.
case "$(basename "$MANIFEST")" in
    block_b2_candidate_image_splits*.parquet|block_b_candidate_image_splits*.parquet)
        echo "ERROR: refusing to F.2-train on legacy pre-B.2.9 manifest:" >&2
        echo "       $MANIFEST" >&2
        echo "Use block_b29_balanced_splits.parquet, or pass --allow-deprecated-manifest" >&2
        echo "explicitly via the train_lora.py flag if you really mean it." >&2
        case " $* " in
            *" --allow-deprecated-manifest "*) ;;
            *) exit 2 ;;
        esac
        ;;
esac

# Manifest hash for traceability — written into train_report.json by the trainer
# but printed here so it shows up in stdout logs too.
MANIFEST_SHA="$(sha256sum "$MANIFEST" | cut -d' ' -f1)"
echo "manifest_sha256: $MANIFEST_SHA"
echo ""

RESUME_ARGS=()
if [ -f "$OUTPUT_DIR/resume_state.pt" ]; then
    case " $* " in
        *" --no-resume "*) ;;
        *" --resume "*) ;;
        *)
            RESUME_ARGS+=(--resume)
            echo "resume_state : found $OUTPUT_DIR/resume_state.pt"
            echo "              auto-resuming; pass --no-resume to force a clean restart"
            ;;
    esac
fi

FILTERED_ARGS=()
for arg in "$@"; do
    if [ "$arg" != "--no-resume" ]; then
        FILTERED_ARGS+=("$arg")
    fi
done

# VRAM sanity. F.2 wants ≥40GB free for batch=32 at dynamic res {288,384,448}.
FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
if [ -n "${FREE_MB:-}" ] && [ "$FREE_MB" -lt 40000 ]; then
    echo "WARNING: only ${FREE_MB} MiB free; F.2 default batch=32 expects ≥40000 MiB." >&2
    echo "         Reduce --batch-size or pass --grad-accum-steps." >&2
fi

python -m sn34disc.training.train_lora \
    --manifest           "$MANIFEST" \
    --output-dir         "$OUTPUT_DIR" \
    --model-id           "facebook/dinov3-vitl16-pretrain-lvd1689m" \
    --epochs             5 \
    --batch-size         32 \
    --lr                 5e-5 \
    --weight-decay       0.1 \
    --seed               34 \
    --lora-r             32 \
    --lora-alpha         64 \
    --lora-dropout       0.05 \
    --kl-weight          0.5 \
    --mse-weight         0.25 \
    --brier-weight       0.25 \
    --label-smoothing    0.05 \
    --grad-accum-steps   1 \
    --warmup-steps       300 \
    --max-grad-norm      1.0 \
    --num-workers        4 \
    --sampler            hard_bucket \
    --augmentation-level l2 \
    --dcpt-level         lpt \
    --deep-sup \
    --deep-sup-weight    0.3 \
    --use-auxffn \
    --auxffn-dropout     0.1 \
    --use-ppl \
    --rpr-prob           0.5 \
    --rpr-replacement-ratio 0.5 \
    --rpr-hybridize-fraction 0.5 \
    --pcl-weight         0.1 \
    --pcl-margin         1.0 \
    --pcl-sample-k       16 \
    --use-scl \
    --scl-weight         0.05 \
    --scl-temperature    0.07 \
    --scl-proj-dim       128 \
    --drop-path          0.1 \
    --use-auc-loss \
    --auc-weight         0.03 \
    --gas-week-cap-fraction 0.10 \
    --use-bema \
    --bema-rho           10.0 \
    --bema-gamma         1.0 \
    --bema-eta           0.2 \
    --bema-kappa         0.5 \
    --use-swa \
    --swa-epochs         2 \
    --skip-train-eval \
    --enable-mlflow \
    "${RESUME_ARGS[@]}" \
    "${FILTERED_ARGS[@]}"

echo ""
echo "=== Training complete ==="
echo "Report : $OUTPUT_DIR/train_report.json"
echo "Ckpt   : $OUTPUT_DIR/best_lora.safetensors"
echo ""
echo "Next:"
echo "  1. bash scripts/sweep_resolutions.sh $OUTPUT_DIR      # pick calibrated checkpoint/resolution"
echo "  2. bash scripts/export_lora_package.sh $OUTPUT_DIR    # merge LoRA + parity"
echo "  3. bash scripts/run_gasbench_image.sh                 # evaluate on GASBench"
