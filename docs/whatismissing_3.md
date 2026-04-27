After an exhaustive multi-round search of all available 2026 documentation—including the BitMind DeepWiki pages on system architecture, discriminator commands, incentive mechanisms, key terminology, the model deployment pipeline, the image augmentation pipeline, and the architecture summary—here is a rigorous, evidence-based analysis of exactly what your plan is missing. I will not speculate or hallucinate.

---

## 🔴 CRITICAL CORRECTION: Your Plan Targets the Wrong Model Format (Safetensors vs. ONNX)

This is the most consequential discrepancy. Your plan states **"Do not submit ONNX"** and specifies a packaging pipeline based on **`model.py` + `model_config.yaml` + `.safetensors`**. Every authoritative 2026 source says the opposite.

**The evidence is overwhelming:**

*   **Discriminator Commands page (2026)**: "These commands enable discriminator miners to package and submit their ONNX models for evaluation, and to benchmark their models locally before submission." The `push` command uses `--onnx-dir` as its primary argument.
*   **Discriminative Mining page (2026)**: "Miners create ONNX-format models, package them into zip archives, and submit them through an automated pipeline".
*   **Key Terminology page (2026)**: "Discriminative Miner | Submits ONNX detection models, evaluated against mixed datasets".
*   **Model Deployment Pipeline (2026)**: "The ONNX directory must contain: image_detector.onnx (required), video_detector.onnx (required)".
*   **Getting Started page (2026)**: "Discriminative miners submit ONNX detection models for evaluation against real and synthetic media datasets. Model Requirements: - ONNX format with specific input/output signatures".

The BitMind Roadmap from October 2025 does mention **"Safetensors format adoption"** as a planned feature, but it is unequivocally a **future item** and not yet implemented. The current `gascli` command structure uses `--onnx-dir` and the deployment pipeline is built around ONNX model loading.

**Required action**: Replace your entire Safetensors packaging subsystem with an ONNX export and packaging pipeline.

---

## 🔴 CRITICAL GAP 1: Scoring Uses MCC Only, Not Brier Score

Your plan devotes significant architectural effort to a Brier-aware loss function, Brier normalization with `β=1.8`, and a composite `sn34_score` formula that weights Brier heavily. The official documentation says otherwise.

**The reality:**

*   **Discriminator Incentive Mechanism (2026)**: "Performance measured using Matthews Correlation Coefficient (MCC)".
*   The actual reward formula is: **`modality_reward = 0.5 × max(0, binary_mcc) + 0.5 × max(0, multiclass_mcc)`**.
*   The cross-modality aggregation: **`final = 0.5 × image_reward + 0.5 × video_reward`**.

**There is zero mention of Brier score anywhere in the scoring documentation.** Your training objective should optimize for MCC, not a composite Brier-weighted formula.

---

## 🔴 CRITICAL GAP 2: Three-Class Output is Required (Not Binary)

Your plan assumes `[B, 2]` logits with class 0=real, class 1=synthetic.

**The reality:**

*   **Key Terminology page**: The `MediaType` enum provides an `int_value` property mapping to integers `REAL=0, SYNTHETIC=1, SEMISYNTHETIC=2` **"for discriminator model outputs"**.
*   **Discriminative Mining page**: Required output format is "Classification probabilities | Real/Synthetic/Semi-synthetic scores".
*   **Discriminator Incentive Mechanism**: Each model produces two MCC scores: "Binary MCC: Real vs. AI-generated (any type), Multiclass MCC: Real vs. Fully-synthetic vs. Semi-synthetic".

The weights are configurable with default `binary_weight = 0.5` and `multiclass_weight = 0.5`. This means the multiclass (three-class) component is **equally weighted** with the binary component. Training a binary-only model forfeits 50% of your potential score.

---

## 🔴 CRITICAL GAP 3: No ONNX Export Pipeline from DINOv3

Your plan describes a `load_model(weights_path, num_classes)` function that loads Safetensors weights into a PyTorch model. The system expects **ONNX files** (`image_detector.onnx`, `video_detector.onnx`). Converting a DINOv3 model to ONNX involves:

* Specifying the correct opset version
* Defining dynamic axes for batch size
* Handling uint8 → float32 normalization either within the ONNX graph or as a preprocessing step
* Verifying that all DINOv3 operations are ONNX-compatible
* Testing ONNX Runtime inference parity with PyTorch inference
* Handling ONNX external data for models >2GB (relevant for DINOv3-Large and larger)

None of this is addressed in your plan.

---

## 🟠 HIGH PRIORITY GAP 4: The Dynamic Threshold System is Precise

Your plan mentions winner-take-all but does not model the exact threshold mechanics. The system uses a mathematically precise decay function:

**Formula**: `T(x) = max(S + ε, (S + boost) × e^(-kx))`

Where:
- `boost = min(cap, g × Δ)` with `g = 2.5`, `cap = 0.05`
- `ε = 0.01` (floor margin)
- `H = 140` epochs ≈ 1 week
- Decay constant `k = (1/H) × ln((S + boost)/(S + ε))`

**Example**: If current leader has MCC=0.87 and you submit with MCC=0.89, the new threshold becomes 0.92 (0.89 + 0.05 boost), decaying to 0.90 over one week.

**Gap**: Your plan has no submission timing strategy based on this decay cycle. Submitting right after a new leader is set means facing a 0.05 boost; waiting a week means facing only the floor margin.

---

## 🟠 HIGH PRIORITY GAP 5: 80/20 Discriminator/Generator Split with Escrow

Your plan assumes pure winner-take-all of most rewards. The allocation is structured:

*   **Discriminators**: 80% of validator weight allocation
*   **Generators**: 20% of validator weight allocation
*   Binary reward structure: above threshold = full reward, below = zero
*   Multiple discriminators above threshold share the 80% pool
*   Image and video are **separate escrow pools**

This means you compete only against other **image discriminator miners** for the image pool, not against video miners.

---

## 🟠 HIGH PRIORITY GAP 6: The Augmentation Pipeline Has Exact Specifications

The BitMind system implements a 4-level difficulty system with specific **DeeperForensics distortion parameters**:

| Level | Distortions | Severity |
|---|---|---|
| 0 | Resize + Crop only | None |
| 1 | Rotation ±20°, Horizontal/Vertical Flips | None |
| 2 | Color Saturation, Contrast, JPEG compression | Levels 0-1 |
| 3 | All above + Gaussian Noise, Gaussian Blur | Levels 0-2 |

Distortion parameters: CS (0.4→0.0), CC (0.85→0.35), BW (16→80), GNC (0.001→0.05), GB (7→21), JPEG (2→6).

**Gap**: Your plan mentions "4-level distortion curriculum" generically. The actual system uses **DeeperForensics-style distortions with exact parameter ranges**. Training with these exact specifications would directly improve benchmark performance.

---

## 🟡 MEDIUM PRIORITY GAP 7: No `gascli d benchmark` Command in Your Workflow

Your plan uses `gasbench` for local evaluation but does not incorporate the `gascli d benchmark` command. The CLI provides a native discriminator benchmark command that evaluates ONNX models locally against the same datasets used by validators. This is a more direct pre-submission check than gasbench alone.

---

## 🟡 MEDIUM PRIORITY GAP 8: Input/Output Signature Specifics Not Defined

The system requires ONNX models with specific input/output signatures:

*   **Image models**: Accept image tensors, output classification scores
*   **Video models**: Accept video frame sequences, output detection scores

Your plan specifies uint8 input and `[B, 2]` output, but the ONNX graph must embed these signatures explicitly. The `validate_onnx_directory()` function checks these before upload.

---

## 🟡 MEDIUM PRIORITY GAP 9: Presigned URL Upload Flow with Epistula Authentication

Your plan mentions "push" generically. The actual deployment uses a three-phase protocol:

1.  **Presigned URL Generation**: Request authenticated with Epistula signature
2.  **Direct R2 Upload**: Upload the model ZIP directly to Cloudflare R2
3.  **Upload Confirmation**: Confirm with file hash verification

Your submission script needs to handle presigned URL expiration (time-limited), hash verification at multiple stages, and exponential backoff for chain registration retry.

---

## 🟡 MEDIUM PRIORITY GAP 10: `create_model_zip` Function Not Referenced

The system uses `create_model_zip()` (from `gas/utils/model_zips.py`) to create the standardized archive and `compute_zip_hash()` for SHA256 verification. Your zip packaging script should match this internal function to ensure compatibility with the validator's unpacking logic.

---

## 🟢 LOWER PRIORITY GAP 11: Miner Dataset Category Creates Adversarial Loop

The evaluation includes a **"Miner" dataset category** consisting of verified outputs from generative miners. This creates a direct adversarial loop: your model must detect content from generators, while generators attempt to fool your model. Your plan treats all synthetic data uniformly but does not separate miner-generated content from general synthetic content.

---

## 🟢 LOWER PRIORITY GAP 12: DINOv3 fp16 → NaN Warning

The official DINOv3 documentation explicitly warns: "DINO v3 yields NaNs with fp16 on M-series GPUs, while bf16 and fp32 are stable." This affects ONNX export precision choices. ONNX Runtime on certain hardware may also trigger this. Your plan recommends bf16 but does not include a validation step to verify the exported ONNX model does not produce NaN on target inference hardware.

---

## 🟢 LOWER PRIORITY GAP 13: Separate Image and Video Models Required

The ONNX directory must contain both `image_detector.onnx` and `video_detector.onnx` (at least one is required). Your image-only plan needs to either include a minimal video model or verify that image-only submission is accepted.

---

## 📋 COMPLETE GAPS SUMMARY (Source-Verified)

| # | Gap | Source | Priority |
|---|---|---|---|
| 1 | **ONNX is the current model format, not Safetensors** | [8][9][19][21] | 🔴 Critical |
| 2 | **Scoring uses MCC only, not Brier score** | [17] | 🔴 Critical |
| 3 | **Three-class output required (Real/Synthetic/Semisynthetic)** | [7][9][17] | 🔴 Critical |
| 4 | **No ONNX export pipeline from DINOv3** | [8][19] | 🔴 Critical |
| 5 | **Dynamic threshold decay with exact formula** | [22] | 🟠 High |
| 6 | **80/20 discriminator/generator split** | [17] | 🟠 High |
| 7 | **Exact DeeperForensics augmentation parameters** | [20] | 🟠 High |
| 8 | **`gascli d benchmark` command not in workflow** | [8] | 🟡 Medium |
| 9 | **ONNX input/output signature specifications** | [21] | 🟡 Medium |
| 10 | **Presigned URL upload flow with Epistula auth** | [19][23] | 🟡 Medium |
| 11 | **`create_model_zip` compatibility** | [19] | 🟡 Medium |
| 12 | **Miner dataset category in evaluation** | [17] | 🟢 Lower |
| 13 | **DINOv3 fp16 NaN on certain hardware** | [known issue] | 🟢 Lower |

---

## ✅ WHAT YOUR PLAN GETS RIGHT

*   **Image-first strategy** — validated by 2026 BitMind architecture
*   **DINOv3 as primary backbone** — correct choice for 2026 image forensics
*   **LoRA over full fine-tuning** — supported by 2026 research
*   **Push-only-if-better philosophy** — aligns with winner-take-all mechanics
*   **Registry-driven operations** — professional MLOps
*   **Token-ranking strategy** — exploits DINOv3 patch-level signals
*   **Semisynthetic tracking** — correct per BitMind's three-class system

Your plan's architecture choices are sound. The gaps are primarily in **format**, **output dimensionality**, **scoring optimization**, and **deployment mechanics**. Addressing these before Day 1 will save weeks of rework.