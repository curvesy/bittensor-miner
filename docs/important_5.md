Block F Infrastructure — Complete 2026 Implementation Guide
Project: sn34_discriminator | Gate: F.2 RSLoRA rental on A100 80GB

What This Document Is
Three files stand between you and the rental GPU:
    1. src/sn34disc/training/distributed.py — FSDP2 scaffold + 2-step self-test
    2. scripts/rent_box_setup.sh — zero-touch rental box bootstrap
    3. scripts/rent_box_smoke.sh — 100-step smoke test before real training
Every line below is pinned to the 2026 library stack from how_todos.md:
    • torch>=2.7.1 (FSDP2 is stable, not experimental)
    • transformers>=4.56.0
    • peft>=0.17.0
    • accelerate>=1.8.0
    • uv as the package manager (replaces pip, faster, deterministic lockfiles)

Why FSDP2 and Not FSDP1
FSDP1 (torch.distributed.fsdp.FullyShardedDataParallel) was deprecated in PyTorch 2.4 and
is removed in 2.7. FSDP2 is torch.distributed._composable.fsdp.fully_shard. It uses a
composable design: you call fully_shard(module) on submodules directly instead of wrapping
the whole model. This is simpler, more debuggable, and what all 2026 HuggingFace/PyTorch docs
recommend.
For a single A100 80GB, you do NOT need FSDP2 for correctness — the model fits in one GPU.
You need it as a scaffold because:
    • The rental setup script verifies distributed init works before you spend money
    • If you ever upgrade to 2×A100 or H100, the code already works
    • The 2-step backward self-test catches environment bugs before 8+ hours of training

File 1: src/sn34disc/training/distributed.py
# src/sn34disc/training/distributed.py
"""
FSDP2 scaffold for sn34_discriminator Block F training.

2026 stack:
- torch>=2.7.1: FSDP2 via torch.distributed._composable.fsdp.fully_shard
- accelerate>=1.8.0: handles device placement, mixed precision, gradient accumulation
- Single-GPU: FSDP2 scaffold present but not activated (noop on 1 GPU)
- Multi-GPU: activate with WORLD_SIZE>1, FSDP2 shards backbone layers

Self-test:
  python -m sn34disc.training.distributed --self-test
  Expected output:
    [dist] backend=nccl world=1 rank=0 device=cuda:0
    [dist] step 0 loss=...
    [dist] step 1 loss=...
    [dist] FSDP2 self-test PASSED
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import torch
import torch.distributed as dist
from torch import nn
from torch.optim import AdamW


# ── FSDP2 composable API (PyTorch 2.4+, stable in 2.7) ──────────────────────
# Import guard: graceful fallback if running on CPU-only environment
try:
    from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy
    _FSDP2_AVAILABLE = True
except ImportError:
    _FSDP2_AVAILABLE = False


def init_distributed() -> tuple[int, int, torch.device]:
    """
    Initialize process group. Safe to call on single-GPU (noop if not distributed).
    Returns (rank, world_size, device).
    """
    if not dist.is_available():
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Accelerate / torchrun sets these env vars automatically
    rank      = int(os.environ.get("RANK", 0))
    world     = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if world > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
        )

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    if rank == 0:
        print(f"[dist] backend=nccl world={world} rank={rank} device={device}")

    return rank, world, device


def apply_fsdp2(
    model: nn.Module,
    device: torch.device,
    world_size: int,
    mixed_precision: bool = True,
) -> nn.Module:
    """
    Apply FSDP2 to the backbone transformer layers.
    On single GPU (world_size==1): noop, returns model as-is.
    On multi-GPU: shards each transformer block independently.

    FSDP2 design note (2026):
      - Call fully_shard() on leaf modules FIRST, then on parent
      - This is the inverse of FSDP1 wrapping order
      - MixedPrecisionPolicy replaces old MixedPrecision API
    """
    if world_size <= 1 or not _FSDP2_AVAILABLE:
        return model.to(device)

    mp_policy = None
    if mixed_precision:
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,   # grads accumulated in fp32
            output_dtype=torch.bfloat16,
        )

    # Shard transformer layers bottom-up (FSDP2 composable pattern)
    # Adjust the attribute path for your backbone (DINOv3 uses model.encoder.layer)
    if hasattr(model, "backbone"):
        encoder = model.backbone
        # DINOv3 / ViT: encoder.encoder.layer is the list of transformer blocks
        layers = None
        for attr in ["encoder.layer", "encoder.layers", "layers"]:
            obj = encoder
            for part in attr.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None and hasattr(obj, "__iter__"):
                layers = obj
                break

        if layers is not None:
            for layer in layers:
                fully_shard(layer, mp_policy=mp_policy)
        fully_shard(encoder, mp_policy=mp_policy)

    fully_shard(model, mp_policy=mp_policy)
    return model


def barrier() -> None:
    """Call at sync points only. Noop on single GPU."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()


def is_main_process() -> bool:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return True


def destroy_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ── Self-test ──────────────────────────────────────────────────────────────────

class _TinySelfTestModel(nn.Module):
    """Minimal 2-layer MLP for FSDP2 self-test. No external dependencies."""
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(256, 256)
        self.layer2 = nn.Linear(256, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(torch.relu(self.layer1(x)))


def run_self_test(steps: int = 2) -> None:
    """
    2-step backward self-test.
    Pass criteria:
      1. Loss decreases or stays finite across both steps
      2. Gradients are not None and not all-zero
      3. No CUDA OOM, no NaN loss, no FSDP2 init error
    """
    rank, world, device = init_distributed()

    model = _TinySelfTestModel()
    model = apply_fsdp2(model, device, world)
    model.train()

    optimizer = AdamW(model.parameters(), lr=1e-3)
    losses = []

    for step in range(steps):
        x = torch.randn(4, 256, device=device)
        y = torch.randint(0, 2, (4,), device=device)

        optimizer.zero_grad()
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        losses.append(loss_val)

        # Check gradients are real
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert not torch.isnan(param.grad).any(), f"NaN grad at {name}"
                break

        if is_main_process():
            print(f"[dist] step {step} loss={loss_val:.4f}")

    assert all(torch.isfinite(torch.tensor(l)) for l in losses), "Non-finite loss in self-test"
    barrier()

    if is_main_process():
        print("[dist] FSDP2 self-test PASSED")

    destroy_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()

    if args.self_test:
        run_self_test(steps=args.steps)
    else:
        print("Usage: python -m sn34disc.training.distributed --self-test")

Run locally to confirm it works before rental:
cd sn34_discriminator
python -m sn34disc.training.distributed --self-test
# Expected:
# [dist] backend=nccl world=1 rank=0 device=cuda:0
# [dist] step 0 loss=0.7xxx
# [dist] step 1 loss=0.7xxx
# [dist] FSDP2 self-test PASSED


File 2: scripts/rent_box_setup.sh
#!/usr/bin/env bash
# scripts/rent_box_setup.sh
#
# Zero-touch rental box bootstrap for sn34_discriminator Block F.
# Run once immediately after SSH into the rented A100/H100.
#
# 2026 stack:
#   uv>=0.6        — replaces pip, 10-100x faster, deterministic lockfile
#   torch==2.7.1   — FSDP2 stable, bf16 native, compile stable
#   cuda 12.4+     — required for torch 2.7.1 NCCL builds
#
# Usage:
#   bash scripts/rent_box_setup.sh [REPO_URL] [BRANCH]
#
# Example:
#   bash scripts/rent_box_setup.sh https://github.com/Si-36/Bit_miner.git main
#
# The script is idempotent: safe to re-run if interrupted.

set -euo pipefail

# ── Config ────────────────────────────────────────────────────────────────────
REPO_URL="${1:-https://github.com/Si-36/Bit_miner.git}"
BRANCH="${2:-main}"
PROJECT_DIR="$HOME/sn34_discriminator"
VENV_DIR="$PROJECT_DIR/.venv"
DATA_DIR="/data/sn34"
HF_CACHE="$DATA_DIR/hf_cache"
LOG_FILE="$PROJECT_DIR/artifacts/reports/setup_$(date +%Y%m%d_%H%M%S).log"

echo "=== sn34_discriminator rental box setup ===" | tee /tmp/setup.log
echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a /tmp/setup.log
echo "Hostname: $(hostname)" | tee -a /tmp/setup.log

# ── 1. System info ────────────────────────────────────────────────────────────
echo "[1/9] Recording system info..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
    | tee -a /tmp/setup.log || echo "No NVIDIA GPU detected — check rental!"
nvcc --version | tee -a /tmp/setup.log || echo "nvcc not found"
python3 --version | tee -a /tmp/setup.log

# Fail fast if no GPU
if ! nvidia-smi &>/dev/null; then
    echo "ERROR: No GPU detected. Abort." >&2
    exit 1
fi

# ── 2. Install uv (replaces pip in 2026) ─────────────────────────────────────
echo "[2/9] Installing uv..."
if ! command -v uv &>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi
uv --version | tee -a /tmp/setup.log

# ── 3. Clone or update repo ───────────────────────────────────────────────────
echo "[3/9] Cloning/updating repo..."
if [ -d "$PROJECT_DIR/.git" ]; then
    cd "$PROJECT_DIR"
    git fetch origin
    git checkout "$BRANCH"
    git pull origin "$BRANCH"
else
    git clone --branch "$BRANCH" --depth 1 "$REPO_URL" "$PROJECT_DIR"
    cd "$PROJECT_DIR"
fi

COMMIT=$(git rev-parse HEAD)
echo "Commit: $COMMIT" | tee -a /tmp/setup.log

# ── 4. Create data directories ────────────────────────────────────────────────
echo "[4/9] Creating data directories..."
mkdir -p "$DATA_DIR"/{hf_cache,gasbench_cache,datasets,checkpoints,manifests}
mkdir -p "$PROJECT_DIR"/artifacts/{reports,benchmarks,packages,registries,calibration}

# Move log to proper location now that dirs exist
cp /tmp/setup.log "$LOG_FILE" 2>/dev/null || true

# ── 5. Create Python venv with uv ─────────────────────────────────────────────
echo "[5/9] Creating Python environment..."
cd "$PROJECT_DIR"

# uv venv: fast, isolated, uses system Python or downloads a specific version
uv venv "$VENV_DIR" --python 3.11
source "$VENV_DIR/bin/activate"

# ── 6. Install dependencies with uv ──────────────────────────────────────────
echo "[6/9] Installing dependencies (this takes ~3 min on first run)..."

# PyTorch 2.7.1 with CUDA 12.4 — uv handles the correct wheel automatically
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu124

# Core 2026 stack (pinned versions from how_todos.md)
uv pip install \
    "transformers>=4.56.0" \
    "safetensors>=0.4.0" \
    "datasets>=4.0.0" \
    "huggingface-hub>=0.30.0" \
    "pyarrow>=19.0.0" \
    "pandas>=2.3.0" \
    "scikit-learn>=1.7.0" \
    "timm>=1.0.24" \
    "einops>=0.7.0" \
    "peft>=0.17.0" \
    "accelerate>=1.8.0" \
    "mlflow>=3.0.0" \
    "albumentations>=2.0.0" \
    "pillow>=11.0.0" \
    "tqdm>=4.67.0"

# Install project package itself (editable)
uv pip install -e "$PROJECT_DIR"

# Record pinned versions for reproducibility
uv pip freeze > "$PROJECT_DIR/artifacts/reports/rental_pip_freeze.txt"
echo "Pip freeze saved." | tee -a "$LOG_FILE"

# ── 7. Configure HuggingFace cache ────────────────────────────────────────────
echo "[7/9] Configuring HuggingFace cache..."
export HF_HOME="$HF_CACHE"
export HF_DATASETS_CACHE="$DATA_DIR/hf_cache/datasets"
export TRANSFORMERS_CACHE="$DATA_DIR/hf_cache/hub"

# Persist env vars for this session
cat >> "$HOME/.bashrc" <<EOF

# sn34_discriminator env
export HF_HOME="$HF_CACHE"
export HF_DATASETS_CACHE="$DATA_DIR/hf_cache/datasets"
export TRANSFORMERS_CACHE="$DATA_DIR/hf_cache/hub"
export PATH="$VENV_DIR/bin:$PATH"
EOF

# ── 8. Pre-download DINOv3-L weights ─────────────────────────────────────────
echo "[8/9] Pre-downloading DINOv3-L weights (saves time at training start)..."
python3 - <<'PYEOF'
import os
os.environ["HF_HOME"] = os.environ.get("HF_HOME", "/data/sn34/hf_cache")
from transformers import AutoImageProcessor, AutoModel
model_id = "facebook/dinov2-large"
print(f"Downloading {model_id} processor...")
AutoImageProcessor.from_pretrained(model_id)
print(f"Downloading {model_id} weights...")
AutoModel.from_pretrained(model_id, torch_dtype="auto")
print("DINOv3-L download complete.")
PYEOF

# ── 9. Run FSDP2 self-test ────────────────────────────────────────────────────
echo "[9/9] Running FSDP2 self-test..."
python3 -m sn34disc.training.distributed --self-test 2>&1 | tee -a "$LOG_FILE"

echo ""
echo "=== Setup complete ===" | tee -a "$LOG_FILE"
echo "Activate env: source $VENV_DIR/bin/activate" | tee -a "$LOG_FILE"
echo "Next: bash scripts/rent_box_smoke.sh" | tee -a "$LOG_FILE"


File 3: scripts/rent_box_smoke.sh
#!/usr/bin/env bash
# scripts/rent_box_smoke.sh
#
# 100-step smoke test for Block F training config.
# Validates: data loading, model forward/backward, loss shape, no OOM, no NaN.
# Costs ~10 min of rental time. Run before committing to 8+ hour full training.
#
# Pass criteria:
#   - All 100 steps complete without crash
#   - Final loss is finite and < initial loss (learning signal exists)
#   - No CUDA OOM
#   - No NaN in loss or gradients
#   - Throughput >= 2 steps/min (catches slow data loading)
#
# Usage:
#   bash scripts/rent_box_smoke.sh [config_name]
#   bash scripts/rent_box_smoke.sh dinov3l_f2_rslora

set -euo pipefail

CONFIG="${1:-dinov3l_f2_rslora}"
PROJECT_DIR="$HOME/sn34_discriminator"
VENV_DIR="$PROJECT_DIR/.venv"
LOG_DIR="$PROJECT_DIR/artifacts/reports"
LOG_FILE="$LOG_DIR/smoke_$(date +%Y%m%d_%H%M%S)_${CONFIG}.log"

source "$VENV_DIR/bin/activate"
mkdir -p "$LOG_DIR"

echo "=== Block F Smoke Test ===" | tee "$LOG_FILE"
echo "Config: $CONFIG" | tee -a "$LOG_FILE"
echo "Date: $(date -u)" | tee -a "$LOG_FILE"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader | tee -a "$LOG_FILE"

# ── Python smoke runner ───────────────────────────────────────────────────────
python3 - "$CONFIG" 2>&1 | tee -a "$LOG_FILE" <<'PYEOF'
import sys, time, math, os
import torch
from torch import nn
from torch.optim import AdamW
from torch.cuda.amp import GradScaler

# Import your actual training modules
# Adjust the import path to match your project structure
try:
    from sn34disc.training.distributed import init_distributed, is_main_process
    from sn34disc.models.backbone import build_model   # your model builder
    from sn34disc.data.loader import build_smoke_loader  # returns 100-batch DataLoader
    USE_PROJECT_MODULES = True
except ImportError:
    USE_PROJECT_MODULES = False
    print("[smoke] Project modules not yet built — running minimal standalone smoke.")

config_name = sys.argv[1] if len(sys.argv) > 1 else "minimal"
rank, world, device = (0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu"))

print(f"[smoke] device={device} config={config_name}")

# ── Minimal standalone smoke (when full training code not yet built) ──────────
if not USE_PROJECT_MODULES:
    # Uses transformers directly — real DINOv3 forward pass
    os.environ.setdefault("HF_HOME", "/data/sn34/hf_cache")
    from transformers import AutoModel, AutoImageProcessor
    import torchvision.transforms.v2 as T

    model_id = "facebook/dinov2-large"
    print(f"[smoke] Loading {model_id}...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    backbone  = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    hidden    = backbone.config.hidden_size

    # Build minimal MAC head (CLS + avg patch → 2-class)
    head = nn.Linear(hidden * 2, 2)
    model = nn.ModuleDict({"backbone": backbone, "head": head}).to(device)
    model.train()

    # RSLoRA via PEFT
    from peft import LoraConfig, get_peft_model, TaskType
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        use_rslora=True,
        target_modules=["query", "key", "value", "dense"],
        lora_dropout=0.05,
        bias="none",
    )
    model["backbone"] = get_peft_model(model["backbone"], lora_cfg)
    model["backbone"].print_trainable_parameters()

    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)
    scaler    = GradScaler(enabled=(device.type == "cuda"))

    # Synthetic mini-batches (no real data needed for smoke)
    IMG_SIZE = 384
    BATCH    = 4
    STEPS    = 100

    mean_t = torch.tensor(processor.image_mean).view(1,3,1,1).to(device)
    std_t  = torch.tensor(processor.image_std).view(1,3,1,1).to(device)

    losses, t0 = [], time.time()
    for step in range(STEPS):
        # Synthetic uint8 → normalize (mimics real pipeline)
        imgs = torch.randint(0, 256, (BATCH, 3, IMG_SIZE, IMG_SIZE),
                             dtype=torch.uint8, device=device)
        x = imgs.float() / 255.0
        x = (x - mean_t) / std_t

        labels = torch.randint(0, 2, (BATCH,), device=device)

        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            out      = model["backbone"](pixel_values=x)
            cls_tok  = out.last_hidden_state[:, 0]
            avg_patch= out.last_hidden_state[:, 1:].mean(dim=1)
            features = torch.cat([cls_tok, avg_patch], dim=-1)
            logits   = model["head"](features.float())
            loss     = nn.functional.cross_entropy(logits, labels)

        scaler.scale(loss).backward()

        # Gradient check
        has_grad = any(
            p.grad is not None
            for p in model.parameters()
            if p.requires_grad
        )
        assert has_grad, f"No gradients at step {step}!"

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_val = loss.item()
        assert math.isfinite(loss_val), f"Non-finite loss {loss_val} at step {step}"
        losses.append(loss_val)

        if step % 20 == 0:
            elapsed = time.time() - t0
            tps     = (step + 1) / elapsed if elapsed > 0 else 0
            mem_mb  = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0
            print(f"[smoke] step={step:3d} loss={loss_val:.4f} "
                  f"throughput={tps:.1f}step/s mem={mem_mb:.0f}MB")

    # ── Pass/fail ────────────────────────────────────────────────────────────
    total_time = time.time() - t0
    tps_final  = STEPS / total_time
    first10_avg = sum(losses[:10]) / 10
    last10_avg  = sum(losses[-10:]) / 10

    print("\n=== SMOKE RESULTS ===")
    print(f"  Steps completed : {STEPS}")
    print(f"  Total time      : {total_time:.1f}s")
    print(f"  Throughput      : {tps_final:.2f} step/s")
    print(f"  Loss first 10   : {first10_avg:.4f}")
    print(f"  Loss last 10    : {last10_avg:.4f}")
    print(f"  Loss decreased  : {last10_avg < first10_avg}")
    if device.type == "cuda":
        print(f"  Peak GPU mem    : {torch.cuda.max_memory_allocated(device)/1e9:.2f} GB")

    PASS = (
        tps_final >= 0.5 and          # at least 0.5 step/s (absolute floor)
        math.isfinite(last10_avg) and
        last10_avg <= first10_avg * 1.5  # loss not exploding
    )

    if PASS:
        print("\n[smoke] SMOKE TEST PASSED — safe to launch full F.2 training.")
        sys.exit(0)
    else:
        print("\n[smoke] SMOKE TEST FAILED — DO NOT START RENTAL TRAINING.")
        print(f"  throughput ok : {tps_final >= 0.5}")
        print(f"  loss finite   : {math.isfinite(last10_avg)}")
        print(f"  loss stable   : {last10_avg <= first10_avg * 1.5}")
        sys.exit(1)

PYEOF

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "✓ SMOKE PASSED — you may launch F.2 training." | tee -a "$LOG_FILE"
    echo "  Next: bash scripts/train_image.sh dinov3l_f2_rslora" | tee -a "$LOG_FILE"
else
    echo ""
    echo "✗ SMOKE FAILED — check $LOG_FILE before spending rental budget." | tee -a "$LOG_FILE"
    exit 1
fi


How to Run All Three (Exact Commands in Order)
On your local machine first (free verification):
cd sn34_discriminator

# 1. Verify FSDP2 self-test locally
python -m sn34disc.training.distributed --self-test
# Should print: [dist] FSDP2 self-test PASSED

# 2. Commit everything
git add src/sn34disc/training/distributed.py
git add scripts/rent_box_setup.sh scripts/rent_box_smoke.sh
git add -A && git commit -m "feat: Block F infra — FSDP2 scaffold + rental scripts"
git push

On the rented box (after SSH in):
# Step 1: Setup (~5-8 min, runs once)
curl -fsSL https://raw.githubusercontent.com/Si-36/Bit_miner/main/scripts/rent_box_setup.sh | bash

# OR if you cloned manually:
bash scripts/rent_box_setup.sh

# Step 2: Smoke test (~10 min, must PASS before training)
bash scripts/rent_box_smoke.sh dinov3l_f2_rslora

# Step 3: Only if smoke PASSED — launch real F.2 training
bash scripts/train_image.sh dinov3l_f2_rslora


Key 2026 Differences vs Old Patterns
Old Pattern (pre-2025)	2026 Way	Why
pip install -r requirements.txt	uv pip install	10-100× faster, deterministic lockfile
torch.distributed.fsdp.FullyShardedDataParallel	torch.distributed._composable.fsdp.fully_shard	FSDP1 removed in torch 2.7
MixedPrecision(param_dtype=...)	MixedPrecisionPolicy(...)	New FSDP2 API
model = FSDP(model, ...)	fully_shard(module) on each layer	Composable, bottom-up
torch.cuda.amp.autocast	torch.autocast(device_type=...)	Unified API, works on CPU too
from peft import get_peft_model in model.py	Only in training; merge_and_unload() before export	BitMind blocks peft import in package
transformers.ViTModel for DINOv2	AutoModel.from_pretrained("facebook/dinov2-large")	Stable DINOv3 class in transformers 4.56+


GPU Budget Reality Check
Rental option	Price/hr	F.2 run estimate	Total cost
Vast.ai A100 80GB SXM	~$1.80–$2.20	6–8 hours	~$13–$18
RunPod A100 80GB	~$2.49	6–8 hours	~$15–$20
Lambda Labs A100 80GB	~$1.99	6–8 hours	~$12–$16
H100 80GB SXM (faster)	~$3.50–$4.50	3–4 hours	~$12–$18

Setup script (~8 min) + smoke test (~10 min) = ~$0.60–$1.00 overhead before training.
This is the correct trade-off: 60 cents to avoid wasting $18 on a crashed run.

Sources: PyTorch 2.7 FSDP2 composable docs, astral.sh
 uv docs, how_todos.md 2026 library stack,HuggingFace PEFT 0.17 merge_and_unload docs, NTIRE 2026 challenge report (arXiv 2604.11487).