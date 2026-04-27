Below are the 24 production-grade gaps still missing from your V3 plan. They fall under four broad areas: **model architecture & training advanced tactics**, **data & augmentation strategies for 2026-optimized training**, **benchmark & production validation gaps**, and **MLOps & operational/economic strategy**.

---

## 1. MODEL ARCHITECTURE & TRAINING ADVANCED TACTICS

The 2026 competition results reveal specific, battle-tested modifications beyond what your current plan covers.

### 1.1 DINOv3-Specific Normalization
Your plan correctly states "apply normalization inside forward," but DINOv3 backbones use **multiple pre-training datasets with different normalization statistics**. Using ImageNet stats (`mean=[0.485,0.456,0.406]`) on an LVD-1689M pre-trained model will hurt performance. The official DINOv3 repo requires dataset-specific normalization; the LVD-1689M variant expects different values that must be reverse-engineered from the checkpoint configuration. Include a pre-flight script that extracts the expected normalization from the HuggingFace config.

### 1.2 GLASS: Global-Local Attention with Stratified Sampling
A January 2026 paper demonstrates **global-local attention with stratified sampling** — combining global and local crop views selected via spatially stratified sampling and aggregated by attention scoring. This fundamentally improves fine-grained artifact detection (critical for high-resolution experts) within feasible compute budgets.

### 1.3 PoundNet: Preventing Catastrophic Forgetting
PoundNet (TPAMI 2026, 10-dataset validation) proves fine-tuning pre-trained models on a single deepfake dataset causes catastrophic forgetting of broad pre-trained knowledge, killing generalization. PoundNet proposes learnable prompts and a balanced objective that **preserves upstream classification capability** while learning detection. Your plan must include a knowledge-retention metric (e.g., ImageNet-1K probe accuracy) and a PoundNet-style knowledge distillation term in the loss.

### 1.4 Effort: Orthogonal Subspace Decomposition
Effort (ICML 2025 Oral) applies SVD to decompose DINOv3's feature space — freezing the principal component subspace (pre-trained world knowledge) while adapting only the residual subspace for forgery detection. This directly targets the private-holdout generalization problem and explicitly addresses the asymmetry phenomenon where models overfit to specific fake patterns.

### 1.5 DINOv3 Token-Ranking Strategy
The cross-generator paper (Nov 2025) proves a **training-free token-ranking** approach: score patch tokens, keep top-K most authenticity-relevant tokens (e.g., 50%), and pool only those before classification. This is a 5-minute add to `model.py`.

### 1.6 Solidity — Dynamic Unlearning of Semantic Shortcuts
A March 2026 paper reveals VLM-based detectors learn superficial semantic shortcuts (e.g., unrealistic scenes) rather than forensic cues, causing generalization collapse. Solidity introduces a gradient-based saliency map analysis to identify and dynamically decorrelate these shortcut neurons from detection. This is essential for real-world scenario robustness.

### 1.7 ConvNeXt DINOv3 as a 30× Faster Expert
DINOv3 ConvNeXt variants (`dinov3_convnext_tiny` through `_large`) provide **~30× faster inference** than ViT-L at equivalent accuracy. A ConvNeXt expert can process high-resolution crops within runtime constraints where ViT-H/14 would time out.

---

## 2. DATA & AUGMENTATION STRATEGIES FOR 2026-OPTIMIZED TRAINING

### 2.1 The NTIRE 2026 Challenge Dataset is Public
The challenge dataset **(108,750 real + 185,750 synthetic images from 42 generators with 36 transformation types)** often becomes public after the workshop — direct access to the exact distribution top miners train on.

### 2.2 Ivy-Fake Benchmark Plus Explainable Detection Pipeline
The Ivy-Fake framework (April 2026) offers **106K+ samples with pixel-level explanation masks** — training with this enables Locate-Then-Examine by providing grounding supervision for suspicious region identification.

### 2.3 TADA: Select, Don't Collect All Synthetic Data
TADA (ICLR 2026) demonstrates most synthetic data brings diminishing returns; failure-mode-driven selection is 3-5× more data-efficient.

### 2.4 QuAD: Quality-Aware Near-Duplicate Calibration
QuAD reveals that **near-duplicate versions of the same image produce inconsistent predictions**. Its quality-weighted fusion provides consistent 8% balanced accuracy gains. This insight should be embedded in your validation and hard-negative mining.

### 2.5 4-Level Distortion Curriculum Specification
The NTIRE champion used 36 transformations spanning five degradation families (JPEG, blur, resize, noise, recapture). Your distortion curriculum must explicitly replicate this exact family breakdown with parameter ranges drawn from the challenge spec.

### 2.6 EvoAug: Learn Augmentations, Don't Hardcode Them
EvoAug (Feb 2026) auto-discovers optimal augmentation sequences using stochastic augmentation trees — automatically finding what manual design misses.

---

## 3. BENCHMARK & PRODUCTION VALIDATION GAPS

### 3.1 Cross-Validation by Generator Leave-One-Out
HEDGE evaluates robustness by **systematically excluding one generator family** during training and testing exclusively on it. This is the only reliable signal of private-holdout generalization before network submission.

### 3.2 Test-Time Transformation Robustness Metric
The NTIRE challenge mandates separate accuracy tracking for clean vs. transformed images. Your benchmark must produce a **transformation-robustness gap** metric (accuracy drop between clean and worst-case transformed images).

### 3.3 C2PA Provenance Metadata
GAS-Station images embed C2PA cryptographic provenance metadata. A module extracting and using this signal (even just in training as a weak label) is a proven differentiator.

### 3.4 The Safetensors-ONNX CLI Gap Must Be Resolved on Day 0
The CLI still references ONNX, but the October 2025 Roadmap mandates Safetensors. A Day-0 script diffing the actual CLI against the roadmap is non-negotiable.

### 3.5 Discriminator-Specific Reward Multiplier
DeepWiki confirms the economic truth: high-performing discriminators earn multipliers beyond base TAO. Your monitoring must track effective TAO/epoch, not just scores.

### 3.6 Adversarial Evasion Testing
ForgeryEraser (Feb 2026) reveals VLM-based detectors inherit shared feature-space vulnerabilities. You must test against universal anti-forensic perturbations, not just standard distortions.

---

## 4. MLOPS & OPERATIONAL/ECONOMIC STRATEGY

### 4.1 Continuous Learning with Replay Buffers and EWC
Face-D²CL (April 2026) implements EWC + replay buffers specifically for deepfake detection, maintaining accuracy on old generators during weekly adaptation. Your refresh loop requires this or risks catastrophic forgetting.

### 4.2 MLflow Experiment Tracking with Three-Phase Strategy
Production-grade miners implement a three-experiment MLflow structure: the screening phase runs cheap/fast experiments, the candidate phase performs full validation, and only submission-tracker runs reach benchmark comparison.

### 4.3 WTA Threshold Decay Timing
The decaying threshold drops from (current best + boost) to (current best + ε) over ~140 epochs. Your submission system must monitor the threshold position within this decay cycle.

### 4.4 GPU Health Monitoring in Training Scripts
A crashed 48-hour training run is catastrophic. Your script must integrate `nvidia-smi` polling, logging GPU utilization/temperature/memory every N steps.

### 4.5 Knowledge Distillation to a 1.25M Parameter Student
A distilled ShuffleNetV2 (1.25M parameters) achieves 95.45% accuracy. This student model can be a free second submission with zero additional training architecture costs.

---

## SUMMARY: THE 24 ADDITIONAL GAPS

| Gap | Priority | Implementation |
|---|---|---|
| DINOv3-specific normalization extraction | 🔴 Critical | Pre-flight config parser |
| GLASS global-local attention | 🔴 Critical | Expert B upgrade |
| PoundNet knowledge retention | 🔴 Critical | Loss function + metric |
| Effort orthogonal subspace | 🟠 High | Alternative training path |
| Token-ranking strategy | 🟠 High | Token ranker module |
| Solidity shortcut unlearning | 🟡 Medium | Gradient analysis tool |
| ConvNeXt DINOv3 expert | 🟡 Medium | Package variant |
| NTIRE 2026 challenge dataset | 🟠 High | Data manifest |
| Ivy-Fake explainable benchmark | 🟡 Medium | Auxiliary training |
| TADA targeted data selection | 🟡 Medium | Failure-mode analysis |
| QuAD quality-weighted calibration | 🟠 High | Calibration upgrade |
| 36-transformation pipeline spec | 🔴 Critical | Augmentation config |
| EvoAug auto-augmentation | 🟢 Advanced | Optimization pipeline |
| Leave-one-out validation by generator | 🟠 High | Benchmark script |
| Transformation-robustness gap metric | 🟠 High | Benchmark script |
| C2PA provenance exploitation | 🟢 Lower | Feature extractor |
| CLI format discrepancy resolution | 🔴 Critical | Day-0 verification |
| Reward multiplier monitoring | 🟠 High | On-chain tracker |
| Adversarial evasion testing | 🟡 Medium | Anti-forensic test suite |
| Continual learning (Face-D²CL) | 🔴 Critical | Weekly refresh pipeline |
| MLflow 3-phase tracking | 🟠 High | Experiment tracker |
| WTA threshold decay timing | 🟠 High | Submission scheduler |
| GPU health monitoring | 🟡 Medium | Training script |
| Knowledge distillation to student | 🟢 Advanced | Distillation pipeline |

These 24 gaps bridge the distance between a conceptual plan and a production-grade, 2026-winning system. The six marked **Critical** must be addressed before Day 1 training begins. The eight marked **High** should be integrated by the end of Week 2.Below are the 24 production-grade gaps still missing from your V3 plan. They fall under four broad areas: **model architecture & training advanced tactics**, **data & augmentation strategies for 2026-optimized training**, **benchmark & production validation gaps**, and **MLOps & operational/economic strategy**.

---

## 1. MODEL ARCHITECTURE & TRAINING ADVANCED TACTICS

The 2026 competition results reveal specific, battle-tested modifications beyond what your current plan covers.

### 1.1 DINOv3-Specific Normalization
Your plan correctly states "apply normalization inside forward," but DINOv3 backbones use **multiple pre-training datasets with different normalization statistics**. Using ImageNet stats (`mean=[0.485,0.456,0.406]`) on an LVD-1689M pre-trained model will hurt performance. The official DINOv3 repo requires dataset-specific normalization; the LVD-1689M variant expects different values that must be reverse-engineered from the checkpoint configuration. Include a pre-flight script that extracts the expected normalization from the HuggingFace config.

### 1.2 GLASS: Global-Local Attention with Stratified Sampling
A January 2026 paper demonstrates **global-local attention with stratified sampling** — combining global and local crop views selected via spatially stratified sampling and aggregated by attention scoring. This fundamentally improves fine-grained artifact detection (critical for high-resolution experts) within feasible compute budgets.

### 1.3 PoundNet: Preventing Catastrophic Forgetting
PoundNet (TPAMI 2026, 10-dataset validation) proves fine-tuning pre-trained models on a single deepfake dataset causes catastrophic forgetting of broad pre-trained knowledge, killing generalization. PoundNet proposes learnable prompts and a balanced objective that **preserves upstream classification capability** while learning detection. Your plan must include a knowledge-retention metric (e.g., ImageNet-1K probe accuracy) and a PoundNet-style knowledge distillation term in the loss.

### 1.4 Effort: Orthogonal Subspace Decomposition
Effort (ICML 2025 Oral) applies SVD to decompose DINOv3's feature space — freezing the principal component subspace (pre-trained world knowledge) while adapting only the residual subspace for forgery detection. This directly targets the private-holdout generalization problem and explicitly addresses the asymmetry phenomenon where models overfit to specific fake patterns.

### 1.5 DINOv3 Token-Ranking Strategy
The cross-generator paper (Nov 2025) proves a **training-free token-ranking** approach: score patch tokens, keep top-K most authenticity-relevant tokens (e.g., 50%), and pool only those before classification. This is a 5-minute add to `model.py`.

### 1.6 Solidity — Dynamic Unlearning of Semantic Shortcuts
A March 2026 paper reveals VLM-based detectors learn superficial semantic shortcuts (e.g., unrealistic scenes) rather than forensic cues, causing generalization collapse. Solidity introduces a gradient-based saliency map analysis to identify and dynamically decorrelate these shortcut neurons from detection. This is essential for real-world scenario robustness.

### 1.7 ConvNeXt DINOv3 as a 30× Faster Expert
DINOv3 ConvNeXt variants (`dinov3_convnext_tiny` through `_large`) provide **~30× faster inference** than ViT-L at equivalent accuracy. A ConvNeXt expert can process high-resolution crops within runtime constraints where ViT-H/14 would time out.

---

## 2. DATA & AUGMENTATION STRATEGIES FOR 2026-OPTIMIZED TRAINING

### 2.1 The NTIRE 2026 Challenge Dataset is Public
The challenge dataset **(108,750 real + 185,750 synthetic images from 42 generators with 36 transformation types)** often becomes public after the workshop — direct access to the exact distribution top miners train on.

### 2.2 Ivy-Fake Benchmark Plus Explainable Detection Pipeline
The Ivy-Fake framework (April 2026) offers **106K+ samples with pixel-level explanation masks** — training with this enables Locate-Then-Examine by providing grounding supervision for suspicious region identification.

### 2.3 TADA: Select, Don't Collect All Synthetic Data
TADA (ICLR 2026) demonstrates most synthetic data brings diminishing returns; failure-mode-driven selection is 3-5× more data-efficient.

### 2.4 QuAD: Quality-Aware Near-Duplicate Calibration
QuAD reveals that **near-duplicate versions of the same image produce inconsistent predictions**. Its quality-weighted fusion provides consistent 8% balanced accuracy gains. This insight should be embedded in your validation and hard-negative mining.

### 2.5 4-Level Distortion Curriculum Specification
The NTIRE champion used 36 transformations spanning five degradation families (JPEG, blur, resize, noise, recapture). Your distortion curriculum must explicitly replicate this exact family breakdown with parameter ranges drawn from the challenge spec.

### 2.6 EvoAug: Learn Augmentations, Don't Hardcode Them
EvoAug (Feb 2026) auto-discovers optimal augmentation sequences using stochastic augmentation trees — automatically finding what manual design misses.

---

## 3. BENCHMARK & PRODUCTION VALIDATION GAPS

### 3.1 Cross-Validation by Generator Leave-One-Out
HEDGE evaluates robustness by **systematically excluding one generator family** during training and testing exclusively on it. This is the only reliable signal of private-holdout generalization before network submission.

### 3.2 Test-Time Transformation Robustness Metric
The NTIRE challenge mandates separate accuracy tracking for clean vs. transformed images. Your benchmark must produce a **transformation-robustness gap** metric (accuracy drop between clean and worst-case transformed images).

### 3.3 C2PA Provenance Metadata
GAS-Station images embed C2PA cryptographic provenance metadata. A module extracting and using this signal (even just in training as a weak label) is a proven differentiator.

### 3.4 The Safetensors-ONNX CLI Gap Must Be Resolved on Day 0
The CLI still references ONNX, but the October 2025 Roadmap mandates Safetensors. A Day-0 script diffing the actual CLI against the roadmap is non-negotiable.

### 3.5 Discriminator-Specific Reward Multiplier
DeepWiki confirms the economic truth: high-performing discriminators earn multipliers beyond base TAO. Your monitoring must track effective TAO/epoch, not just scores.

### 3.6 Adversarial Evasion Testing
ForgeryEraser (Feb 2026) reveals VLM-based detectors inherit shared feature-space vulnerabilities. You must test against universal anti-forensic perturbations, not just standard distortions.

---

## 4. MLOPS & OPERATIONAL/ECONOMIC STRATEGY

### 4.1 Continuous Learning with Replay Buffers and EWC
Face-D²CL (April 2026) implements EWC + replay buffers specifically for deepfake detection, maintaining accuracy on old generators during weekly adaptation. Your refresh loop requires this or risks catastrophic forgetting.

### 4.2 MLflow Experiment Tracking with Three-Phase Strategy
Production-grade miners implement a three-experiment MLflow structure: the screening phase runs cheap/fast experiments, the candidate phase performs full validation, and only submission-tracker runs reach benchmark comparison.

### 4.3 WTA Threshold Decay Timing
The decaying threshold drops from (current best + boost) to (current best + ε) over ~140 epochs. Your submission system must monitor the threshold position within this decay cycle.

### 4.4 GPU Health Monitoring in Training Scripts
A crashed 48-hour training run is catastrophic. Your script must integrate `nvidia-smi` polling, logging GPU utilization/temperature/memory every N steps.

### 4.5 Knowledge Distillation to a 1.25M Parameter Student
A distilled ShuffleNetV2 (1.25M parameters) achieves 95.45% accuracy. This student model can be a free second submission with zero additional training architecture costs.

---

## SUMMARY: THE 24 ADDITIONAL GAPS

| Gap | Priority | Implementation |
|---|---|---|
| DINOv3-specific normalization extraction | 🔴 Critical | Pre-flight config parser |
| GLASS global-local attention | 🔴 Critical | Expert B upgrade |
| PoundNet knowledge retention | 🔴 Critical | Loss function + metric |
| Effort orthogonal subspace | 🟠 High | Alternative training path |
| Token-ranking strategy | 🟠 High | Token ranker module |
| Solidity shortcut unlearning | 🟡 Medium | Gradient analysis tool |
| ConvNeXt DINOv3 expert | 🟡 Medium | Package variant |
| NTIRE 2026 challenge dataset | 🟠 High | Data manifest |
| Ivy-Fake explainable benchmark | 🟡 Medium | Auxiliary training |
| TADA targeted data selection | 🟡 Medium | Failure-mode analysis |
| QuAD quality-weighted calibration | 🟠 High | Calibration upgrade |
| 36-transformation pipeline spec | 🔴 Critical | Augmentation config |
| EvoAug auto-augmentation | 🟢 Advanced | Optimization pipeline |
| Leave-one-out validation by generator | 🟠 High | Benchmark script |
| Transformation-robustness gap metric | 🟠 High | Benchmark script |
| C2PA provenance exploitation | 🟢 Lower | Feature extractor |
| CLI format discrepancy resolution | 🔴 Critical | Day-0 verification |
| Reward multiplier monitoring | 🟠 High | On-chain tracker |
| Adversarial evasion testing | 🟡 Medium | Anti-forensic test suite |
| Continual learning (Face-D²CL) | 🔴 Critical | Weekly refresh pipeline |
| MLflow 3-phase tracking | 🟠 High | Experiment tracker |
| WTA threshold decay timing | 🟠 High | Submission scheduler |
| GPU health monitoring | 🟡 Medium | Training script |
| Knowledge distillation to student | 🟢 Advanced | Distillation pipeline |

These 24 gaps bridge the distance between a conceptual plan and a production-grade, 2026-winning system. The six marked **Critical** must be addressed before Day 1 training begins. The eight marked **High** should be integrated by the end of Week 2.