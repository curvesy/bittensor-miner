I did an exhaustive search across all the latest 2026 papers, GitHub repos, BitMind docs, and competition results. Here's everything I found and exactly what needs to be added to make your plan unbeatable.

---

## CRITICAL ARCHITECTURE & LIBRARY SPECIFICATIONS

| What's Missing | Why It Matters | Exact Value |
|---|---|---|
| DINOv3 HuggingFace model ID | Your plan says "DINOv3-Large" generically. You need the exact repo | `facebook/dinov3-vitl16-pretrain-lvd1689m` (300M params, ViT-L/16 backbone) |
| PyTorch version floor | DINOv3 won't load on older versions | **PyTorch ≥ 2.7.1** required, Linux-only |
| Transformers version floor | DINOv3 support added here | **transformers ≥ 4.56.0** |
| timm version floor | Alternative loading path for DINOv3 | **timm ≥ 1.0.20** supports DINOv3 backbones |
| DINOv3 input resolution | ViT-L native patch size dictates optimal resize | **288×288** for ViT-L/16 (matches 16×16 patch grid), **448×448** for high-res expert |

## MODEL FORMAT: SAFETENSORS IS THE 2026 STANDARD

Your plan correctly identifies Safetensors as the format. The BitMind October 2025 roadmap explicitly announced "Safetensors format adoption for more efficient and secure model storage". Older DeepWiki pages still reference ONNX in some places, but the current gasbench spec and the roadmap both point to `.safetensors` as the required format. **Do not use ONNX.**

## WHAT YOUR COMPETITORS ARE ACTUALLY DOING IN 2026

### Champion: Ant Group (MICV Team) — NTIRE 2026 Winner [ROC-AUC: 0.9723]
- **Backbone**: DINOv3-7B (6.7B parameters) — not Large, not Huge, but the 7-billion parameter variant
- **Architecture**: Dual-stream parallel ensemble
- **Training data**: Millions of samples covering WildFake, Z-Image, Seedream, Nano-banana-pro — all open datasets
- **Key Innovation**: "Locate-Then-Examine" two-stage paradigm — first find suspicious regions using attention maps, then do detailed high-resolution examination
- **Distortion pipeline**: Full-chain simulation from single noise to multi-degradation, replicating social media re-upload, re-photography, etc.
- **Open-sourced**: Released a comprehensive AIGC detection resource repository on GitHub

### 4th Place: HEDGE Framework
- **Route A**: Three DINOv3-Huge detectors via staged data expansion + augmentation escalation
- **Route B**: High-resolution branch (448×448) for fine-grained cues
- **Route C**: MetaCLIP2 for backbone heterogeneity (NOT generic CLIP)
- **Fusion**: Logit-space weighted averaging + lightweight dual-gating mechanism for outlier/majority-error handling

### FeatDistill Framework (2026)
- **Ensemble**: Four ViT backbones (CLIP + SigLIP variants) for complementary forensic cues
- **Training**: Two-stage paradigm — first binary classification, then dense feature-level self-distillation for representation alignment
- **Efficiency**: Only ~10 GB peak GPU memory despite ensemble

---

## WHAT YOUR PLAN IS MISSING (SPECIFIC GAPS WITH EXACT SPECS)

### Gap 1: DINOv3 Model Variant Choice
Your plan says "DINOv3-Large" but the champion used **DINOv3-7B**. The 7B variant is available on HuggingFace as `facebook/dinov3-vit7b16-pretrain-lvd1689m`. HEDGE used **DINOv3-Huge** (840M params). Your plan should tier these:
- **Week 1-2**: ViT-L/16 (300M) for rapid iteration
- **Week 3+**: ViT-H/16+ (840M) or ViT-7B (6.7B) for competition

### Gap 2: ConvNeXt Variants Not Mentioned
FeatDistill and DINOv3 papers show ConvNeXt backbones (29M-198M params) are extremely efficient alternatives. DINOv3 supports ConvNeXt backbones: `dinov3_convnext_tiny` through `dinov3_convnext_large`. These train faster and use less memory than ViT variants.

### Gap 3: No MetaCLIP2 Specification
Your V3 says "CLIP ViT-L/14". HEDGE explicitly used **MetaCLIP2** — available on HuggingFace. The "Simplicity Prevails" paper (Feb 2026) proves MetaCLIP2 + DINOv3 frozen features with a linear probe establish SOTA for generalizable AIGI detection.

### Gap 4: No Two-Stage Training Paradigm
FeatDistill and UniGenDet both use two-stage training:
1. Stage 1: Standard binary classification objective
2. Stage 2: Dense feature-level self-distillation for representation alignment

This mitigates overfitting and improves cross-generator generalization.

### Gap 5: No Locate-Then-Examine Module
The champion's key innovation was **"first locate suspicious regions, then detailed examination"**. Your V2 processes images in a single pass. For V3, you need:
- Stage 1: DINOv3 attention maps → identify candidate forgery regions
- Stage 2: High-resolution crop analysis on those regions
- This is what enabled 0.9723 ROC-AUC on robust samples

### Gap 6: No Dual-Gating Fusion
Your V2 uses simple weighted averaging. HEDGE uses a **dual-gating mechanism**:
- **Outlier gate**: Suppresses branch predictions that deviate significantly
- **Majority-error gate**: Corrects cases where majority of branches agree on wrong answer

### Gap 7: Missing Data Augmentation Library Specs
Your plan lists augmentations generically. The champion used a structured pipeline with offline degradation modeling. Specific tools:
- **albumentations** library for JPEG compression, blur, resize, noise
- **torchvision.transforms** for color jitter, random crops
- **imgaug** or custom pipelines for compound distortions
- 36 transformation types were used in the NTIRE challenge dataset

### Gap 8: Missing Metric Weight Details
Your plan mentions sn34_score but doesn't specify the **actual validator reward formula**:
- `modality_reward = binary_weight × max(0, binary_mcc) + multiclass_weight × max(0, multiclass_mcc)`
- Default: `binary_weight=0.5`, `multiclass_weight=0.5`
- Final: `final_reward = image_weight × image_reward + video_weight × video_reward`
- Default: `image_weight=0.5`, `video_weight=0.5`

### Gap 9: Missing EMA Score Dynamics
Validator scores use exponential moving averages — your model's final reward isn't instant but converges over epochs. This means:
- You can't just push once and observe — you need sustained performance
- Weekly refreshes must maintain or improve quality

### Gap 10: Missing C2PA Metadata Opportunity
BitMind uses C2PA cryptographic provenance metadata embedded in generated content. Top miners could potentially exploit this for detection where available.

### Gap 11: Missing Reproducibility Specs
For professional-grade reproducibility:
- HuggingFace dataset loading with **commit hashes**, not just dataset names
- **Deterministic** training with fixed seeds (`torch.manual_seed`, `np.random.seed`)
- Model weight checksums (SHA256) for every checkpoint

### Gap 12: Missing Validation Script for Sandbox Imports
GASBench sandbox restricts imports. You need a pre-flight script that:
- Statically analyzes `model.py` for imports
- Checks against whitelist: `torch`, `torch.nn`, `safetensors`, `transformers`, standard library only
- Fails the build if any blocked import is found

### Gap 13: Missing Perceptual Hash Deduplication Tool
Your plan mentions perceptual hashing but doesn't specify the tool. Use:
- **`imagehash`** library (pHash, dHash, aHash)
- **`imagededup`** package for automated deduplication pipelines
- Store phash in Parquet manifest for every image

### Gap 14: Missing Albumentations Version
For the 4-level distortion curriculum, use:
- **albumentations ≥ 1.4.0** (2025+) — supports all JPEG, blur, noise transforms
- **kornia** for GPU-accelerated augmentations (faster training)

---

## DATA: YOUR REFERENCES ARE CORRECT BUT INCOMPLETE

Your plan's data acquisition list is solid. Here's what's **confirmed as the most important** from the BitMind blog itself:

### Tier 0 (critical):
- `gasstation/gs-images-v3` — **600,000+ adversarial images**, refreshed continuously by generative miners

### Tier 1 (bite the bullet and pull now):
- `bitmind/Dalle-3-1M` — 1M+ high-quality synthetic images
- `drawthingsai/megalith-10m` — 10-12M real photos from Flickr
- `jackyhate/text-to-image-2M` — 2M synthetic pairs
- `bitmind/JourneyDB`, `bitmind/GenImage_MidJourney`, `bitmind/klingai-images`
- `bitmind/face-swap` for semisynthetic

### What you MISS:
- `bitmind/FakeClue` variants — ~100k+ samples specifically mentioned in BitMind docs
- `Rapidata/bananamark-dataset` — semisynthetic, validated for real-world scenarios
- The NTIRE 2026 challenge dataset itself (108,750 real + 185,750 generated from 42 generators with 36 transformations)

---

## SUMMARY: WHAT TO TELL YOUR AGENT

Your V3 plan is about 80% complete. To reach "championship" level, add these **14 specific items**:

1. Specify exact model ID: `facebook/dinov3-vitl16-pretrain-lvd1689m` (ViT-L), with path to `facebook/dinov3-vit7b16-pretrain-lvd1689m` (ViT-7B) for later
2. Add PyTorch ≥ 2.7.1, transformers ≥ 4.56.0, timm ≥ 1.0.20 version requirements
3. Add ConvNeXt DINOv3 backbone as an option (`dinov3_convnext_large`)
4. Specify MetaCLIP2 (not generic CLIP) for heterogeneous branch: `facebook/metaclip2-vitl14`
5. Add two-stage training paradigm: binary classification → feature self-distillation
6. Add Locate-Then-Examine module for V3 (attention-map-based region proposal)
7. Add dual-gating fusion mechanism (outlier gate + majority-error gate) for ensemble
8. Add exact validator reward formula: `modality_reward = 0.5×max(0,binary_mcc) + 0.5×max(0,multiclass_mcc)`
9. Add EMA score awareness: sustained quality trumps one-time spikes
10. Add albumentations ≥ 1.4.0 and imagehash library specifications
11. Add C2PA metadata extraction opportunity (where available)
12. Add sandbox import validator script (`validate_imports.py`)
13. Add BitMind's `FakeClue` and `bananamark-dataset` to data manifest
14. Add NTIRE-2026 challenge dataset as optional supplementary training data

**Your intuition was right: don't clone DINOv3-IML** (it's for localization, not classification). **Don't build a self-generation pipeline** (GAS-Station provides enough adversarial data). **Use HuggingFace transformers** to load DINOv3 with `AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m")` and add your binary classification head.