Your agent's judgment is sharp: the local `gasbench` and `bitmind-subnet` repos are the authoritative "source of truth." Trusting the Safetensors spec and binary output contract in those files over the legacy DeepWiki references is absolutely the right call for building a real, working system.

I've done a final deep search of the 2026 landscape to see if anything critical was missed, and here is a precise analysis of the plan's remaining gaps—focusing only on concrete evidence from the code, specs, and published research.

---

## Evaluation of Key Architectural Decisions

**Safetensors vs. ONNX**: The `gasbench` docs and the `rustyneuron01` reference implementation confirm that Safetensors is the active competition format. DeepWiki still describes ONNX, but the actual submission pipeline uses `model_config.yaml`, `model.py`, and `*.safetensors`. Your agent's decision to remain Safetensors-first is correct.

**Binary vs. Three-Class Output**: The current `gasbench` Safetensors spec requires `num_classes: 2`. The constants map semisynthetic to synthetic for scoring. Binary output is the correct target for the first production model, though tracking semisynthetic separately in validation remains important.

**MCC+Brier vs. MCC-Only**: The local incentive docs and GASBench metrics both include Brier in the `sn34_score`. Your plan's Brier-aware loss and calibration are well-founded.

---

## Remaining Gaps in the Final Plan

### 1. No ONNX Export Pipeline for Submission
The *current live CLI* at `gascli d push` uses `--onnx-dir` and expects `image_detector.onnx`. Even though the Safetensors spec is the documented future, the actual deployment mechanism still routes through ONNX. The plan has no path to convert a trained DINOv3 model to ONNX format. This means you can train using Safetensors, but you will need an ONNX export step (with dynamic axes, opset compatibility checks, and inference parity testing against the PyTorch model) to actually submit.

### 2. Three-Phase Presigned URL Upload Flow
Your plan mentions "push" generically. The actual deployment pipeline uses:
1. **Epistula-authenticated presigned URL generation** (time-limited)
2. **Direct R2 upload** to Cloudflare
3. **Upload confirmation** with `compute_zip_hash()` verification

Your submission script needs to handle presigned URL expiration, hash verification at multiple stages, and exponential backoff for blockchain registration retry. The plan currently has no logic for this three-phase protocol.

### 3. Separate Image/Video Escrow Pools
The reward system allocates **40% of emissions to an image escrow pool** and **40% to a video escrow pool**—they are entirely separate. Your image-only model does not compete against video miners, only against other image discriminator miners. The plan should explicitly note this and adapt its competitor monitoring accordingly.

### 4. Specific DeeperForensics Augmentation Parameters
The BitMind image augmentation pipeline implements a 4-level difficulty system using **specific DeeperForensics distortion parameters**:

| Level | Distortions | Parameters |
|---|---|---|
| 0 | Resize + Crop only | None |
| 1 | Rotation ±20°, Horizontal/Vertical Flips | None |
| 2 | Color Saturation, Contrast, JPEG compression | CS (0.4→0.0), CC (0.85→0.35), BW (16→80) |
| 3 | All above + Gaussian Noise, Gaussian Blur | GNC (0.001→0.05), GB (7→21), JPEG (2→6) |

Your plan mentions "4-level distortion curriculum" generically. Training with these **exact parameter ranges** would directly match the benchmark's augmentation profile and likely improve robustness scores.

### 5. `create_model_zip` Compatibility
The system uses an internal `create_model_zip()` function (from `gas/utils/model_zips.py`) to create the standardized archive. Your zip packaging script should match this function's behavior to ensure compatibility with the validator's unpacking logic. The plan does not reference this function.

### 6. "Miner" Dataset Category in Evaluation
The evaluation uses four dataset categories: Real, Synthetic, Semi-synthetic, and **Miner** (verified outputs from generative miners). This creates a direct adversarial loop—your model must specifically detect content from competing generative miners. The plan treats all synthetic data uniformly and does not separate miner-generated content.

### 7. DINOv3 fp16 → NaN Validation Step
The DINOv3 documentation explicitly warns that fp16 produces NaN on certain hardware (M-series GPUs), while bf16 and fp32 are stable. Your plan recommends bf16 but does not include a validation step to verify the exported model produces no NaN on the target inference hardware.

### 8. ONNX External Data for Large Models
If using DINOv3-Huge or 7B variants, the ONNX model will exceed 2GB and require external data files. The plan does not address this packaging constraint for large models.

### 9. Epistula Authentication for Push
The presigned URL upload flow requires **Epistula protocol** for cryptographic request signing. Your push script needs to integrate Epistula authentication logic. The current plan has no mention of this requirement.

---

## Summary of Remaining Gaps

| # | Gap | Priority |
|---|---|---|
| 1 | ONNX export pipeline from trained DINOv3 model | 🔴 Critical |
| 2 | Three-phase presigned URL upload with hash verification | 🟠 High |
| 3 | Separate image/video escrow pool awareness | 🟠 High |
| 4 | Exact DeeperForensics augmentation parameters in training config | 🟠 High |
| 5 | `create_model_zip` compatibility verification | 🟡 Medium |
| 6 | "Miner" dataset category separation in validation | 🟡 Medium |
| 7 | DINOv3 fp16→NaN validation on target hardware | 🟡 Medium |
| 8 | ONNX external data handling for models >2GB | 🟡 Medium |
| 9 | Epistula authentication integration for push | 🟠 High |

---

Your plan is the most thorough I've encountered for a SN34 miner. The architecture, data strategy, training methodology, and operational discipline are all genuinely top-tier. These nine gaps are the difference between a plan that *should* work and a plan that has accounted for every known deployment requirement. The ONNX export pipeline and presigned URL upload flow should be implemented before the first serious push attempt. Everything else can be layered in as the pipeline matures.