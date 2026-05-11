#!/usr/bin/env bash
# sn34_discriminator/scripts/rent_box_setup.sh
#
# Zero-touch bootstrap for a rental GPU box (A100 80GB / H100 / A6000).
# Run once immediately after SSH in. Idempotent: safe to re-run if interrupted.
#
# Usage:
#   bash scripts/rent_box_setup.sh [REPO_URL] [BRANCH]
#
# Example:
#   bash scripts/rent_box_setup.sh https://github.com/Si-36/Bit_miner.git main
#
# Pass criteria before exiting:
#   - GPU detected with >= 38 GB VRAM
#   - modern torch with CUDA installed and importable
#   - sn34disc package importable
#   - DINOv3-L weights cached locally
#   - FSDP2 self-test status == pass
#   - Setup report written to artifacts/reports/

set -euo pipefail

# ── Config ─────────────────────────────────────────────────────────────────────
REPO_URL="${1:-https://github.com/Si-36/Bit_miner.git}"
BRANCH="${2:-main}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -f "$SCRIPT_PROJECT_DIR/pyproject.toml" ]; then
    DEFAULT_PROJECT_DIR="$SCRIPT_PROJECT_DIR"
else
    DEFAULT_PROJECT_DIR="$HOME/sn34_discriminator"
fi
PROJECT_DIR="${PROJECT_DIR:-$DEFAULT_PROJECT_DIR}"
VENV_DIR="$PROJECT_DIR/.venv"

# Put the large GASBench image cache on the largest rental-local disk by
# default. Most providers mount the extra SSD at /ephemeral; the root disk is
# often only 100GB and cannot hold the full image cache. DATA_DIR still
# overrides. HuggingFace model cache is intentionally separate below.
choose_data_dir() {
    local candidate
    for candidate in "/ephemeral/sn34_data" "/data/sn34" "$HOME/sn34_data"; do
        if mkdir -p "$candidate" 2>/dev/null; then
            printf '%s\n' "$candidate"
            return 0
        fi

        # Some rental images mount /ephemeral owned by root. Use passwordless
        # sudo only; never block waiting for a password in setup.
        if command -v sudo >/dev/null 2>&1 \
            && sudo -n mkdir -p "$candidate" 2>/dev/null \
            && sudo -n chown -R "$(id -u):$(id -g)" "$candidate" 2>/dev/null; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done

    echo "ERROR: could not create a writable data directory." >&2
    return 1
}

if [ -z "${DATA_DIR:-}" ]; then
    DATA_DIR="$(choose_data_dir)"
fi
HF_CACHE="${HF_HOME:-$HOME/sn34_hf_cache}"
DINO_MODEL_ID="facebook/dinov3-vitl16-pretrain-lvd1689m"
# Modern stable rental default. PyTorch 2.10 supports CUDA 12.8 as a stable
# build target; keep these overrideable so a rental image can force a newer
# torch only after the smoke chain and parity prove compatibility.
#
# Examples:
#   TORCH_CUDA_TAG=cu126 bash scripts/rent_box_setup.sh
#   TORCH_VERSION=2.11.0 TORCHVISION_VERSION=0.26.0 TORCH_CUDA_TAG=cu130 bash scripts/rent_box_setup.sh
TORCH_VERSION="${TORCH_VERSION:-2.10.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.25.0}"
TORCH_CUDA_TAG="${TORCH_CUDA_TAG:-cu128}"

REPORT_DIR="$PROJECT_DIR/artifacts/reports"
SETUP_LOG="/tmp/sn34_setup_$(date +%Y%m%d_%H%M%S).log"

echo "=== sn34_discriminator rental box setup ===" | tee "$SETUP_LOG"
echo "date:   $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$SETUP_LOG"
echo "host:   $(hostname)" | tee -a "$SETUP_LOG"
echo "repo:   $REPO_URL @ $BRANCH" | tee -a "$SETUP_LOG"
echo "project_dir: $PROJECT_DIR" | tee -a "$SETUP_LOG"

# ── 1. GPU check (hard fail) ───────────────────────────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "[1/9] GPU check..." | tee -a "$SETUP_LOG"
if ! command -v nvidia-smi &>/dev/null; then
    echo "ERROR: nvidia-smi not found. Is this a GPU box?" >&2
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader | tee -a "$SETUP_LOG"

GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "$GPU_MEM_MB" -lt 38000 ]; then
    echo "ERROR: GPU has ${GPU_MEM_MB}MB. Need >= 40GB for F.2 DINOv3-L at 448px." >&2
    echo "For 80GB: r=64 and 512px are safe." >&2
    exit 1
fi
echo "GPU VRAM: ${GPU_MEM_MB}MB — OK" | tee -a "$SETUP_LOG"

# ── 2. Install uv (replaces pip; 2026 standard) ───────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "[2/9] Installing uv..." | tee -a "$SETUP_LOG"
if ! command -v uv &>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Add to PATH for this session
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv --version | tee -a "$SETUP_LOG"

# ── 3. Clone or fast-update repo ──────────────────────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "[3/9] Repo sync..." | tee -a "$SETUP_LOG"
if [ -d "$PROJECT_DIR/.git" ]; then
    cd "$PROJECT_DIR"
    git fetch origin
    git checkout "$BRANCH"
    git pull --ff-only origin "$BRANCH"
elif [ -f "$PROJECT_DIR/pyproject.toml" ]; then
    cd "$PROJECT_DIR"
    echo "Using existing project checkout at $PROJECT_DIR" | tee -a "$SETUP_LOG"
else
    git clone --branch "$BRANCH" --depth 1 "$REPO_URL" "$PROJECT_DIR"
    cd "$PROJECT_DIR"
fi
COMMIT=$(git rev-parse HEAD 2>/dev/null || git -C "$PROJECT_DIR/.." rev-parse HEAD 2>/dev/null || echo "unknown")
echo "commit: $COMMIT" | tee -a "$SETUP_LOG"

# ── 4. Directories ────────────────────────────────────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "[4/9] Creating directories..." | tee -a "$SETUP_LOG"
mkdir -p "$DATA_DIR/gasbench_cache"
mkdir -p "$HF_CACHE"/{hub,datasets,xet}
mkdir -p "$PROJECT_DIR/artifacts"/{reports,packages,calibration,manifests}
mkdir -p "$REPORT_DIR"

# Keep the common ~/sn34_data path usable while still storing bytes on the
# selected large disk. Do not overwrite a real existing directory.
if [ "$DATA_DIR" != "$HOME/sn34_data" ]; then
    if [ ! -e "$HOME/sn34_data" ]; then
        ln -s "$DATA_DIR" "$HOME/sn34_data"
        echo "linked ~/sn34_data -> $DATA_DIR" | tee -a "$SETUP_LOG"
    elif [ -L "$HOME/sn34_data" ]; then
        CURRENT_LINK="$(readlink "$HOME/sn34_data" || true)"
        if [ "$CURRENT_LINK" != "$DATA_DIR" ]; then
            ln -sfn "$DATA_DIR" "$HOME/sn34_data"
            echo "updated ~/sn34_data -> $DATA_DIR" | tee -a "$SETUP_LOG"
        fi
    else
        echo "WARNING: $HOME/sn34_data exists and is not a symlink; leaving it untouched." | tee -a "$SETUP_LOG"
    fi
fi

# Move log now that report dir exists
cp "$SETUP_LOG" "$REPORT_DIR/setup_$(date +%Y%m%d_%H%M%S).log" 2>/dev/null || true

# ── 5. Python venv ────────────────────────────────────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "[5/9] Creating Python 3.11 venv..." | tee -a "$SETUP_LOG"
cd "$PROJECT_DIR"
uv venv "$VENV_DIR" --python 3.11
# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"
python --version | tee -a "$SETUP_LOG"

# ── 6. Install deps with uv ───────────────────────────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "[6/9] Installing dependencies (~3 min first run)..." | tee -a "$SETUP_LOG"

# PyTorch CUDA wheels — must install before project to get the right CUDA build.
# Do not rely on the system CUDA toolkit; the PyTorch wheel carries the CUDA
# runtime. The wheel tag must exist for the requested torch version.
uv pip install \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    --index-url "https://download.pytorch.org/whl/${TORCH_CUDA_TAG}" \
    2>&1 | tee -a "$SETUP_LOG"

# Project package (editable — pulls all training deps from pyproject.toml)
uv pip install -e "$PROJECT_DIR" 2>&1 | tee -a "$SETUP_LOG"

# GASBench is an evaluation/data tool, not part of the training stack. Install
# it without dependencies so its pinned torchvision does not downgrade/conflict
# with the modern torch/torchvision stack used for F.2 training.
GASBENCH_SPEC="${GASBENCH_SPEC:-git+https://github.com/BitMind-AI/gasbench.git@main}"
uv pip install --no-deps "$GASBENCH_SPEC" 2>&1 | tee -a "$SETUP_LOG"

# Runtime deps that GASBench imports at module import / CLI time. Keep this list
# explicit so GASBench cannot force its pinned torch/torchvision versions.
GASBENCH_RUNTIME_DEPS=(
    "decord>=0.6.0"
    "modelscope>=1.24.0"
    "onnxruntime>=1.23.0"
    "opencv-python-headless>=4.10.0"
    "soundfile>=0.13.0"
    "librosa>=0.11.0"
)
uv pip install "${GASBENCH_RUNTIME_DEPS[@]}" 2>&1 | tee -a "$SETUP_LOG"

# Freeze exact versions for reproducibility
uv pip freeze > "$REPORT_DIR/rental_pip_freeze.txt"
echo "pip freeze saved to $REPORT_DIR/rental_pip_freeze.txt" | tee -a "$SETUP_LOG"

# Quick import sanity (incl. gasbench, installed separately with --no-deps)
python -c "
import torch, transformers, peft, accelerate, safetensors, albumentations, gasbench, onnxruntime
print(f'torch         {torch.__version__}  CUDA={torch.cuda.is_available()}')
print(f'transformers  {transformers.__version__}')
print(f'peft          {peft.__version__}')
print(f'accelerate    {accelerate.__version__}')
print(f'albumentations {albumentations.__version__}')
print(f'gasbench      {getattr(gasbench, \"__version__\", \"installed\")}')
print(f'onnxruntime   {onnxruntime.__version__}')
" | tee -a "$SETUP_LOG"

# Verify gasbench module/CLI. Use `python -m` instead of relying on a console
# script name because direct Git installs can differ in entry-point exposure.
if python -m gasbench.cli --version >/dev/null 2>&1; then
    echo "gasbench CLI : python -m gasbench.cli" | tee -a "$SETUP_LOG"
else
    echo "ERROR: gasbench CLI not importable after install. Aborting." >&2
    exit 1
fi

# ── 7. HuggingFace cache/auth env ─────────────────────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "[7/9] Configuring HuggingFace cache/auth..." | tee -a "$SETUP_LOG"
export HF_HOME="$HF_CACHE"
export HF_DATASETS_CACHE="$HF_CACHE/datasets"
export HF_HUB_CACHE="$HF_CACHE/hub"
export HF_XET_CACHE="$HF_CACHE/xet"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"

# Persist for future sessions in this rental box
# 2026 single-source-of-truth env vars. SN34_DATA_ROOT is what the trainer,
# sweep, exporter, and verifier all consult to find the gasbench cache.
export SN34_DATA_ROOT="$DATA_DIR"
export GASBENCH_CACHE="$DATA_DIR/gasbench_cache"

cat >> "$HOME/.bashrc" <<BASHRC

# sn34_discriminator Block F env — added by rent_box_setup.sh
export SN34_DATA_ROOT="$DATA_DIR"
export DATA_DIR="$DATA_DIR"
export GASBENCH_CACHE="$DATA_DIR/gasbench_cache"
export HF_HOME="$HF_CACHE"
export HF_DATASETS_CACHE="$HF_CACHE/datasets"
export HF_HUB_CACHE="$HF_CACHE/hub"
export HF_XET_CACHE="$HF_CACHE/xet"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export PATH="$VENV_DIR/bin:\$PATH"
BASHRC
echo "HF_HOME=$HF_HOME" | tee -a "$SETUP_LOG"
echo "HF_HUB_CACHE=$HF_HUB_CACHE" | tee -a "$SETUP_LOG"

# Current HF CLI is `hf auth ...`. `HF_TOKEN` is preferred on ephemeral rental
# boxes because it avoids writing secrets into scripts or git. If set, validate
# and store it under the configured HF_HOME so later AutoModel calls can use it.
# Trim accidental spaces/newlines from copied tokens. A token like
# " hf_xxx\n" makes httpx reject the Authorization header before HF sees it.
if [ -n "${HF_TOKEN:-}" ]; then
    HF_TOKEN="$(printf '%s' "$HF_TOKEN" | tr -d '[:space:]')"
    export HF_TOKEN
    echo "HF_TOKEN detected; logging into Hugging Face with hf auth login..." | tee -a "$SETUP_LOG"
    hf auth login --token "$HF_TOKEN" --no-add-to-git-credential 2>&1 | tee -a "$SETUP_LOG"
    hf auth whoami 2>&1 | tee -a "$SETUP_LOG"
else
    echo "HF_TOKEN not set. Public/previously-cached HF repos will work; gated repos may fail." | tee -a "$SETUP_LOG"
    echo "If DINOv3 download fails with 401/403, export HF_TOKEN and rerun setup." | tee -a "$SETUP_LOG"
fi

# ── 8. Pre-download DINOv3-L ─────────────────────────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "[8/9] Pre-downloading DINOv3-L ($DINO_MODEL_ID)..." | tee -a "$SETUP_LOG"
echo "This saves ~1.2GB download at training start." | tee -a "$SETUP_LOG"
python - <<PYEOF 2>&1 | tee -a "$SETUP_LOG"
import os
os.environ["HF_HOME"] = "$HF_CACHE"
os.environ["HF_HUB_CACHE"] = "$HF_CACHE/hub"
from transformers import AutoConfig, AutoModel
model_id = "$DINO_MODEL_ID"
print(f"Downloading config for {model_id}...")
cfg = AutoConfig.from_pretrained(model_id)
print(f"  hidden_size={cfg.hidden_size}  num_layers={cfg.num_hidden_layers}")
print(f"Downloading weights for {model_id}...")
m = AutoModel.from_pretrained(model_id)
params = sum(p.numel() for p in m.parameters()) / 1e6
print(f"  {params:.0f}M parameters — cached OK")
del m
PYEOF

# ── 9. FSDP2 self-test (hard gate) ────────────────────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "[9/9] Running FSDP2 self-test..." | tee -a "$SETUP_LOG"
FSDP_REPORT="$REPORT_DIR/fsdp2_selftest_$(date +%Y%m%d_%H%M%S).json"

python -m sn34disc.training.distributed \
    --device cuda \
    --steps 2 \
    --report "$FSDP_REPORT" \
    2>&1 | tee -a "$SETUP_LOG"

# Parse result
FSDP_STATUS=$(python -c "import json; print(json.load(open('$FSDP_REPORT'))['status'])" 2>/dev/null || echo "error")
if [ "$FSDP_STATUS" != "pass" ]; then
    echo "" | tee -a "$SETUP_LOG"
    echo "FATAL: FSDP2 self-test status='$FSDP_STATUS'. Do not proceed." >&2
    echo "Check $FSDP_REPORT for details." >&2
    exit 1
fi
echo "FSDP2 self-test: PASSED" | tee -a "$SETUP_LOG"

# ── Done ──────────────────────────────────────────────────────────────────────
echo "" | tee -a "$SETUP_LOG"
echo "=================================================" | tee -a "$SETUP_LOG"
echo " Setup complete — rental box is ready for F.2." | tee -a "$SETUP_LOG"
echo "=================================================" | tee -a "$SETUP_LOG"
echo "" | tee -a "$SETUP_LOG"
echo "Activate env : source $VENV_DIR/bin/activate"
echo ""
echo "Env vars now active in this shell (also persisted in ~/.bashrc):"
echo "  SN34_DATA_ROOT  = $DATA_DIR"
echo "  GASBENCH_CACHE  = $DATA_DIR/gasbench_cache"
echo "  HF_HOME         = $HF_CACHE"
echo "  runs/checkpoints = $PROJECT_DIR/runs"
echo ""
echo "Next steps (2026 winning recipe):"
echo "  1. bash scripts/download_data_on_rental.sh   # ~3-5 h, 138 GB"
echo "  2. bash scripts/build_b29_manifest.sh        # 32K train, GAS=30%, holdout W19"
echo "  3. bash scripts/verify_b29_data.sh           # hard-fail if any path missing"
echo "  4. bash scripts/f2_smoke_chain.sh            # 1-epoch end-to-end smoke"
echo "  5. bash scripts/train_image.sh               # paid F.2 run (~3-4 h)"
echo "  6. bash scripts/sweep_resolutions.sh <run>   # pick calibrated winner"
echo "  7. bash scripts/export_lora_package.sh <run> # merge LoRA + parity"
echo "  8. bash scripts/run_gasbench_image.sh <pkg>  # pre-push score estimate"
echo ""
echo "Report saved : $REPORT_DIR/"
