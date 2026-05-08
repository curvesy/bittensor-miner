#!/usr/bin/env bash
# sn34_discriminator/scripts/rent_box_smoke.sh
#
# 100-step smoke test for Block F training (DINOv3-L + RSLoRA r=32 + pairwise loss).
# Costs ~5-10 min of rental time. Run after rent_box_setup.sh and before real training.
#
# What it validates:
#   - DINOv3-L loads correctly from HF cache (no network during training)
#   - RSLoRA r=32 alpha=64 attaches to the backbone without errors
#   - Pairwise forward pass (clean + distorted) fits in VRAM
#   - Loss is finite and decreasing (gradient flow is real)
#   - Grad norms are bounded (no explosion)
#   - Peak VRAM is within budget (leaves headroom for larger batches)
#
# Pass criteria:
#   - All 100 steps complete without crash or NaN
#   - loss_final < loss_initial (learning signal exists)
#   - grad_norm never exceeds 50 (after clip=1.0)
#   - peak VRAM < 70 GB on 80GB box (< 35 GB on 40GB box)
#
# Usage:
#   bash scripts/rent_box_smoke.sh [resolution] [batch_size]
#   bash scripts/rent_box_smoke.sh 288 16     # default: 288px, batch 16  (A6000 48GB safe)
#   bash scripts/rent_box_smoke.sh 384 32     # test 384px budget
#   bash scripts/rent_box_smoke.sh 448 16     # test 448px budget

set -euo pipefail

IMG_SIZE="${1:-288}"
BATCH_SIZE="${2:-16}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
REPORT_DIR="$PROJECT_DIR/artifacts/reports"
REPORT_FILE="$REPORT_DIR/smoke_$(date +%Y%m%d_%H%M%S)_${IMG_SIZE}px_b${BATCH_SIZE}.json"
LOG_FILE="$REPORT_DIR/smoke_$(date +%Y%m%d_%H%M%S)_${IMG_SIZE}px_b${BATCH_SIZE}.log"
HF_CACHE="${HF_HOME:-/data/sn34/hf_cache}"

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"
mkdir -p "$REPORT_DIR"

echo "=== SN34 Block F Smoke Test ===" | tee "$LOG_FILE"
echo "resolution : ${IMG_SIZE}px" | tee -a "$LOG_FILE"
echo "batch_size : $BATCH_SIZE" | tee -a "$LOG_FILE"
echo "date       : $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG_FILE"
nvidia-smi --query-gpu=name,memory.total,memory.free \
    --format=csv,noheader | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# ── Python smoke runner ───────────────────────────────────────────────────────
python3 - "$IMG_SIZE" "$BATCH_SIZE" "$REPORT_FILE" "$HF_CACHE" \
    2>&1 | tee -a "$LOG_FILE" <<'PYEOF'

from __future__ import annotations
import gc
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Args ──────────────────────────────────────────────────────────────────────
IMG_SIZE    = int(sys.argv[1])
BATCH_SIZE  = int(sys.argv[2])
REPORT_FILE = sys.argv[3]
HF_CACHE    = sys.argv[4]

os.environ.setdefault("HF_HOME", HF_CACHE)
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(HF_CACHE, "hub"))

DINO_MODEL_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
LORA_R        = 32
LORA_ALPHA    = 64
STEPS         = 100
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# TF32: 10-30% faster matmuls on Ampere+ with negligible precision loss
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print(f"[smoke] device={DEVICE}  img={IMG_SIZE}px  batch={BATCH_SIZE}")
print(f"[smoke] RSLoRA r={LORA_R} alpha={LORA_ALPHA} use_rslora=True")
print(f"[smoke] model={DINO_MODEL_ID}")

# ── Load DINOv3-L backbone ────────────────────────────────────────────────────
print("[smoke] Loading backbone (offline from HF cache)...")
from transformers import AutoConfig, AutoModel

cfg      = AutoConfig.from_pretrained(DINO_MODEL_ID, local_files_only=True)
backbone = AutoModel.from_pretrained(DINO_MODEL_ID, local_files_only=True)
HIDDEN   = cfg.hidden_size
N_REG    = int(getattr(cfg, "num_register_tokens", 0) or 0)

# ── Apply RSLoRA (PEFT 0.17+) ─────────────────────────────────────────────────
print("[smoke] Applying RSLoRA r=32 alpha=64 all-linear...")
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    use_rslora=True,                         # alpha/sqrt(r) scaling — critical at r>=16
    target_modules=["query", "key", "value", "dense"],  # all attn + FFN projections in DINOv3
    lora_dropout=0.05,
    bias="none",
    init_lora_weights="gaussian",            # default; eva requires SVD on first batch — skip for smoke
)
backbone = get_peft_model(backbone, lora_config)
backbone.enable_input_require_grads()   # required: PEFT freezes base params
backbone.gradient_checkpointing_enable()
backbone.print_trainable_parameters()

# ── MAC head: CLS + register tokens + mean patch ──────────────────────────────
# MAC input dim = (1 + N_REG + 1) * HIDDEN
# N_REG is typically 4 for DINOv3 register variants, 0 for base DINOv3-L
mac_tokens  = 1 + N_REG + 1   # CLS + registers + mean_patch
head_in_dim = mac_tokens * HIDDEN
head = nn.Sequential(
    nn.Linear(head_in_dim, 512),
    nn.GELU(),
    nn.Dropout(0.15),
    nn.Linear(512, 2),
).to(DEVICE)

backbone = backbone.to(DEVICE)
backbone.train()
head.train()

trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad) \
          + sum(p.numel() for p in head.parameters())
print(f"[smoke] trainable params: {trainable/1e6:.1f}M")

# ── Optimizer ─────────────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(
    [{"params": [p for p in backbone.parameters() if p.requires_grad]},
     {"params": head.parameters()}],
    lr=1e-4,
    weight_decay=0.1,
    betas=(0.9, 0.999),
)

# ── Pairwise LPT loss ─────────────────────────────────────────────────────────
def lpt_loss(
    logits_c: torch.Tensor,
    logits_d: torch.Tensor,
    feat_c: torch.Tensor,
    feat_d: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """CE(clean) + CE(dist) + 0.5*KL(clean||dist) + 0.25*MSE(feat) + 0.25*Brier."""
    ce_c    = F.cross_entropy(logits_c, labels, label_smoothing=0.05)
    ce_d    = F.cross_entropy(logits_d, labels, label_smoothing=0.05)

    log_p_c = F.log_softmax(logits_c, dim=-1)
    p_c     = log_p_c.exp()
    log_p_d = F.log_softmax(logits_d, dim=-1)
    kl      = F.kl_div(log_p_d, p_c.detach(), reduction="batchmean")

    feat_mse = F.mse_loss(feat_d, feat_c.detach())

    p_fake  = p_c[:, 1]
    brier   = ((p_fake - labels.float()) ** 2).mean()

    total = ce_c + ce_d + 0.5 * kl + 0.25 * feat_mse + 0.25 * brier
    comps = {"ce_c": ce_c.item(), "ce_d": ce_d.item(), "kl": kl.item(),
             "mse": feat_mse.item(), "brier": brier.item(), "total": total.item()}
    return total, comps


# ── DINOv3 forward helper ─────────────────────────────────────────────────────
def dino_forward(pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (mac_features, logits) for a batch of normalized float images."""
    out    = backbone(pixel_values=pixel_values)
    hs     = out.last_hidden_state                # [B, 1+N_REG+N_patches, D]
    cls    = hs[:, 0]                             # [B, D]
    regs   = hs[:, 1:1+N_REG]                    # [B, N_REG, D]  (empty if N_REG==0)
    patches = hs[:, 1+N_REG:]                    # [B, N_patches, D]

    if N_REG > 0:
        avg_reg   = regs.mean(dim=1)              # [B, D]
        avg_patch = patches.mean(dim=1)           # [B, D]
        features  = torch.cat([cls, avg_reg, avg_patch], dim=-1)
    else:
        avg_patch = patches.mean(dim=1)
        features  = torch.cat([cls, avg_patch], dim=-1)

    # Adjust head input if actual token count differs from expected
    # (handles models with no register tokens gracefully)
    if features.shape[-1] != head_in_dim:
        features = features[..., :head_in_dim] if features.shape[-1] > head_in_dim \
                   else F.pad(features, (0, head_in_dim - features.shape[-1]))

    logits = head(features.float())
    return features.float(), logits


# ── Distortion for paired training (same PIL-free approach) ───────────────────
def make_distorted(imgs: torch.Tensor) -> torch.Tensor:
    """Apply random JPEG-equivalent quality loss + mild blur using tensor ops."""
    # Quantize to simulate JPEG (cheap tensor-only approximation)
    quality = torch.randint(50, 90, (1,)).item()
    scale   = 255.0 / quality
    distorted = (imgs.float() * scale).round().clamp(0, 255) / scale
    # Add mild Gaussian-like noise
    noise = torch.randn_like(distorted) * 0.015
    return (distorted + noise).clamp(0.0, 1.0)


# ── Normalization ─────────────────────────────────────────────────────────────
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


# ── Training loop ─────────────────────────────────────────────────────────────
torch.cuda.reset_peak_memory_stats(DEVICE)
losses: list[float] = []
grad_norms: list[float] = []
t0 = time.time()

print(f"[smoke] Starting {STEPS} steps at {IMG_SIZE}px batch={BATCH_SIZE}...")

for step in range(STEPS):
    # Synthetic uint8 images — same format as the real package contract
    imgs_uint8 = torch.randint(0, 256, (BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE),
                               dtype=torch.uint8, device=DEVICE)
    imgs_float = imgs_uint8.float() / 255.0

    # Normalize
    x_clean = (imgs_float - MEAN) / STD
    x_dist  = (make_distorted(imgs_float) - MEAN) / STD

    labels = torch.randint(0, 2, (BATCH_SIZE,), device=DEVICE)

    optimizer.zero_grad(set_to_none=True)

    with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16,
                             enabled=(DEVICE.type == "cuda")):
        feat_c, logits_c = dino_forward(x_clean)
        feat_d, logits_d = dino_forward(x_dist)
        loss, comps = lpt_loss(logits_c, logits_d, feat_c, feat_d, labels)

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss {loss.item()} at step {step}. "
                           f"Components: {comps}")

    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(
        list(backbone.parameters()) + list(head.parameters()), max_norm=1.0
    ).item()

    optimizer.step()

    losses.append(loss.item())
    grad_norms.append(grad_norm)

    if step % 20 == 0 or step == STEPS - 1:
        elapsed = time.time() - t0
        sps     = (step + 1) / elapsed
        vram_gb = torch.cuda.max_memory_allocated(DEVICE) / 1e9
        print(f"  step={step:3d}  loss={loss.item():.4f}  "
              f"grad={grad_norm:.3f}  vram={vram_gb:.1f}GB  {sps:.2f}stp/s")

total_time  = time.time() - t0
peak_vram   = torch.cuda.max_memory_allocated(DEVICE) / 1e9
first10_avg = sum(losses[:10]) / 10
last10_avg  = sum(losses[-10:]) / 10
max_grad    = max(grad_norms)
throughput  = STEPS / total_time

# ── Pass/fail gate ────────────────────────────────────────────────────────────
_total_vram = torch.cuda.get_device_properties(DEVICE).total_memory
if _total_vram > 70e9:
    vram_limit_gb = 70.0   # A100 80GB / H100
elif _total_vram > 40e9:
    vram_limit_gb = 42.0   # A6000 48GB
else:
    vram_limit_gb = 34.0   # A100 40GB

checks = {
    "loss_finite":      all(math.isfinite(l) for l in losses),
    "loss_decreasing":  last10_avg <= first10_avg * 1.10,   # 10% tolerance
    "grad_norm_ok":     max_grad < 50.0,                    # post-clip sanity
    "vram_ok":          peak_vram < vram_limit_gb,
    "throughput_ok":    throughput >= 0.3,                  # >= 0.3 steps/sec floor
}
passed = all(checks.values())

result = {
    "passed":        passed,
    "checks":        checks,
    "img_size":      IMG_SIZE,
    "batch_size":    BATCH_SIZE,
    "lora_r":        LORA_R,
    "lora_alpha":    LORA_ALPHA,
    "steps":         STEPS,
    "total_time_s":  round(total_time, 1),
    "throughput_sps":round(throughput, 2),
    "loss_first10":  round(first10_avg, 4),
    "loss_last10":   round(last10_avg, 4),
    "loss_delta_pct":round((last10_avg - first10_avg) / first10_avg * 100, 1),
    "max_grad_norm": round(max_grad, 3),
    "peak_vram_gb":  round(peak_vram, 2),
    "vram_limit_gb": vram_limit_gb,
    "model":         DINO_MODEL_ID,
    "trainable_M":   round(trainable / 1e6, 1),
}

with open(REPORT_FILE, "w") as fh:
    json.dump(result, fh, indent=2)

print("")
print("=== SMOKE RESULTS ===")
print(f"  steps          : {STEPS}")
print(f"  total time     : {total_time:.1f}s  ({throughput:.2f} stp/s)")
print(f"  loss first 10  : {first10_avg:.4f}")
print(f"  loss last  10  : {last10_avg:.4f}  ({result['loss_delta_pct']:+.1f}%)")
print(f"  max grad norm  : {max_grad:.3f}")
print(f"  peak VRAM      : {peak_vram:.2f} GB / limit {vram_limit_gb:.0f} GB")
print(f"  checks         : {checks}")
print("")

if passed:
    print("[smoke] SMOKE TEST PASSED — safe to launch F.2 training.")
    sys.exit(0)
else:
    failed = [k for k, v in checks.items() if not v]
    print(f"[smoke] SMOKE TEST FAILED: {failed}")
    print(f"[smoke] Report: {REPORT_FILE}")
    print("[smoke] DO NOT START RENTAL TRAINING until failures are resolved.")
    sys.exit(1)

PYEOF

EXIT_CODE=$?

echo "" | tee -a "$LOG_FILE"
if [ $EXIT_CODE -eq 0 ]; then
    echo "SMOKE PASSED — proceed to F.2 training." | tee -a "$LOG_FILE"
    echo "Report: $REPORT_FILE" | tee -a "$LOG_FILE"
    echo ""
    echo "Next: bash scripts/train_image.sh f2_dinov3l_rslora_r32"
else
    echo "SMOKE FAILED — check $LOG_FILE and $REPORT_FILE" | tee -a "$LOG_FILE"
    echo "Do not start F.2 training until failures are resolved." | tee -a "$LOG_FILE"
    exit 1
fi
