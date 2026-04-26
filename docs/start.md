Here is the honest direct answer, informed by what actually won at NTIRE 2026 and how those backbones compare on deepfake-relevant tasks:
Best setup for you in 2026
Start with DINOv3-Large, not CLIP ViT-L/14 and not C-RADIOv4.arxiv+2
Here is why, and what to do with each:
DINOv3 — the clear winner for your use case
DINOv3 was Meta AI's August 2025 release: trained on 1.7 billion images via pure self-supervised learning, no text labels, available in ViT-S/14, ViT-B/14, ViT-L/14, ViT-H/14, and ViT-7B. The key point for you is that the LOGER paper, which placed 2nd at NTIRE 2026 out of 94 teams, reports DINOv3-Huge achieving 99.4% averaged accuracy on HydraFake even without Focal Loss, augmentation, or ensemble — a result that surpasses every specialized deepfake detector like Veritas (90.7%) and Co-SPY (84.7%) by a massive margin.meta+2
DINOv3 works so well because it was trained with Gram anchoring, which stabilizes patch-level features at high resolution. That directly helps deepfake detection because most forgery artifacts are local and high-frequency: boundary inconsistencies, compression traces, texture irregularities. DINOv3 preserves those signals better than CLIP or any text-supervised backbone.scitepress+3
The LOGER team also explicitly said: "full-parameter fine-tuning rather than LoRA or linear probing, because the gap between VFM pre-training objective and forensic binary classification is large enough that partial adaptation tends to underfit forgery-relevant cues." So with DINOv3-Large, you fine-tune the full model, not just a head.arxiv
And the GenD WACV 2026 paper confirms: when they switched from CLIP ViT-L/14 to DINOv3 ViT-L/16 for their best-generalizing model, performance improved substantially across all 14 benchmark datasets.cmp.felk.cvut
Use DINOv3-Large as your primary backbone. If you have the GPU budget (A100 or H100), start here.
C-RADIOv4 — clever but not the best for this task
C-RADIOv4-H (631M parameters) distills three teachers at once: SigLIP2, DINOv3, and SAM3. It hits 83.09% zero-shot ImageNet accuracy, which is competitive, and its ViTDet windowed attention mode makes high-resolution inference fast.youtubehuggingface+1
However, nobody has shown C-RADIOv4 is best for deepfake detection specifically. NTIRE 2026's top 10 teams used DINOv3 and MetaCLIP2, not C-RADIOv4. The reason is that distillation models like C-RADIO balance multiple tasks — classification, segmentation, dense prediction — and that multi-task compression means they are somewhat diluted for the deep forensic detail sensitivity that DINOv3's pure self-supervised patch training excels at.reddit+2youtubemeta+1
C-RADIOv4 is worth adding as a third model in your ensemble to get heterogeneity (different pre-training objective = different error pattern), but it should not be your primary backbone.
CLIP ViT-L/14 — good but second choice
CLIP ViT-L/14 is strong and the GenD paper showed excellent generalization with LayerNorm-only fine-tuning. However, NTIRE 2026's winners explicitly chose DINOv3 over CLIP because DINOv3 captures local spatial and structural details far better than CLIP, which is trained to match text and therefore encodes high-level semantics rather than fine forensic features.arxiv+3
Use CLIP ViT-L/14 as your second backbone in the ensemble for heterogeneity: DINOv3 handles local artifacts, CLIP/MetaCLIP2 handles semantic context. That is exactly what LOGER did with M1+M2 (DINOv3-Huge) and M3 (MetaCLIP2-Huge).arxiv
The exact setup recommendation
ModelRoleFine-tuning stylePriority
DINOv3-Large
Primary global backbone
Full fine-tune
Build first
CLIP ViT-L/14
Secondary semantic backbone
LayerNorm-only (GenD)
Build second
DINOv3-Large (higher res)
M2 variant at higher resolution
Full fine-tune from M1
Build third
C-RADIOv4-H
Optional 4th model for heterogeneity
Head-only or LoRA
Add if GPU allows
arxiv+2
Fuse all models in logit space with simple averaging. After fusion, run temperature scaling on a held-out validation split to fix calibration and maximize your Brier score contribution to sn34_score.icml+2
Why not LoRA for DINOv3
The LOGER team answered this directly: "the gap between VFM pre-training and forensic classification is large enough that LoRA or linear probing underfits." LoRA is fine for LLMs where you are adapting within the same domain, but for deepfake detection you need the full spatial feature representation to reorganize. Full fine-tune on DINOv3 is the right call. If memory is tight, use bf16 weights and gradient checkpointing, not LoRA.arxiv
Summary
Best 2026 setup: DINOv3-Large (full fine-tune) as primary → CLIP ViT-L/14 (LayerNorm-only) as secondary → fuse in logit space → temperature scale. Add C-RADIOv4 as a fourth model later for extra heterogeneity. Not single model, not LoRA on DINOv3, not C-RADIOv4 as your first choice.huggingface+4This is exactly what you need. You now have the actual winner's code patterns from NTIRE 2026 — 511 teams competed, and the top 2 agree on the same answer. Let me give you the full picture.
The NTIRE 2026 verdict
The NTIRE 2026 Robust AI-Generated Image Detection in the Wild challenge ran in conjunction with CVPR 2026, attracted 511 participants, and used 293,750 images from 42 generators with 36 real-world degradation types. This is the most directly relevant 2026 benchmark to BitMind SN34 because both measure the same thing: can your model detect AI-generated images robustly in the wild, not just on clean lab data.arxiv+1
The winner (MICV team, Robust AUC 0.9723) and runner-up (Ant International, 0.9721) both arrived at essentially the same architecture: multiple DINOv3 backbones, heterogeneous ensemble, aggressive robustness augmentation, Focal Loss, AdamW + SWA. The conclusions from the challenge organizers: "most final solutions used Expert-base architecture with several different models and Transformer-based architectures." No team won with a single large backbone alone.arxiv
The best backbone in 2026
DINOv3 is the dominant backbone in 2026 for this task. Both MICV and Ant International chose DINOv3 ensembles, and Ant International explicitly evaluated eva02-large, eva-giant, siglip2-giant, and DINOv3-7B — then confirmed DINOv3-7B gave the best performance and generalization. The INTSIG team used a 5-model ensemble combining DINOv3-Huge (4 variants at different resolutions/augmentation intensities) plus MetaCLIP2 Giant as the backbone swap.arxiv
CLIP ViT-L/14 is the second best option and is more accessible. The GenD paper, published at WACV 2026, showed that fine-tuning only the LayerNorm parameters of a frozen CLIP ViT-L/14 (0.03% of total parameters) with L2 normalization and metric learning achieves SOTA generalization across 14 benchmark datasets from 2019–2025. This is a very strong and practical approach if you don't have 32 A100s.github+2
EVA-CLIP is the third strong option, used by TeleAI-TeleGuard for LoRA-based pairwise training with KL divergence consistency loss between clean and distorted versions.arxiv
Concrete architecture: What to build
You have GPU budget and time, so here is the exact winning architecture you should replicate and adapt for BitMind SN34:
Global branch (mandatory first)
Use CLIP ViT-L/14 fine-tuned with LayerNorm-only tuning (GenD pattern), because it is practical, achieves SOTA generalization, and the code is simpler than DINOv3-7B. If you want stronger and have A100/H100:cmp.felk.cvut+1
text
DINOv3-Large or DINOv3-Huge → MLP head (1280 → 256 → 2)
The key is: freeze most of the backbone, tune only LayerNorm or the last 2–3 blocks. Do not do full fine-tuning unless you have 32 A100s and millions of training samples.arxiv+2
Local branch (for maximum MCC)
Add a patch-level MIL top-k branch (LOGER pattern). Split the input image into patches (e.g., 16×16 patches at 224×224), run each patch through a lightweight classifier, and then top-k pool — take only the most suspicious kkk patches and aggregate their logits. This is exactly what LOGER's local branch does and why LOGER outperforms global-only models on face-swap and inpainting tasks.arxiv+1
Fusion
Fuse in logit space, not probability space. The NTIRE 2026 winner and LOGER both use logit averaging rather than probability averaging because it preserves the full confidence range and avoids squashing effects from softmax.arxiv+1
Final calibration step
After training, apply temperature scaling on a held-out validation split. A single learnable temperature TTT is optimized to minimize NLL on held-out data, which improves Brier score (BitMind's second scoring metric) with zero impact on MCC. This step alone can improve your sn34_score because Brier is sensitive to overconfident wrong predictions.icml+2
Training recipe from NTIRE 2026 winners
The MICV winning training setup, adapted for BitMind scale:
text
Backbone:         DINOv3-Large (or CLIP ViT-L/14 if GPU-limited)
Input resolution: 256×256 or 512×512 (larger = better generalization)
Head:             Linear 1280 → 256 → 2

Loss:             Focal Loss (γ=2.0, α=0.5)
                  — do NOT use plain CrossEntropy; Focal handles hard negatives
Optimizer:        AdamW (lr=1e-5, wd=0.02)
Schedule:         Linear warmup 1 epoch → Cosine Annealing
SWA:              Apply in final 10–20% of epochs
                  — SWA averages weights for more stable, generalizable final model

Augmentation (hierarchical, difficulty-aware):
  Level 1 (Clean):  no augmentation
  Level 2 (Mild):   1–3 distortions (blur, noise, jpeg, crop)
  Level 3 (Medium): 3–5 distortions, higher severity
  Level 4 (Hard):   5–6 distortions, max severity
  → Sample each level with equal probability

Data pairing:     Always pair real images with their fake counterparts 
                  from the SAME source video/image — GenD paper proves this 
                  is essential to prevent shortcut learning
Data: what to train on
BitMind evaluates against refreshed GAS-Station data plus public and hidden benchmarks. Your training data should cover:github
GAS-Station (HuggingFace gasstation org) — the actual source data used in BitMind evaluation, generated by BitMind validators using SDXL, FLUX.1-dev, Janus-Pro-7B, CogVideoX, HunyuanVideo, and more.github
Public deepfake benchmarks: FaceForensics++, Celeb-DF-v2, DFDC, DFDCP — the standard cross-dataset generalization suite.github+1
NTIRE 2026 training split (HuggingFace deepfakesMSU/NTIRE-RobustAIGenDetection-train) — 108,750 real + 185,750 AI-generated images from 20 generators, designed for robustness.huggingface+1
WildFake, GenImage, AIGIBench — additional diversity that NTIRE 2026 MICV winner explicitly included.arxiv
Train real-fake pairs from the same source wherever possible.arxiv
Why ensemble beats single huge model (the real reason)
The NTIRE 2026 data proves this numerically. Ant International tested DINOv3-7B alone first, then wrapped it in a dual-expert ensemble — and the ensemble outperformed the single 7B model. INTSIG ran 5 models with different resolutions, backbone families, and augmentation levels, then fused them with dual-gating correction logic that detects when high-confidence specialist models disagree with the fused output and corrects accordingly.arxiv
The mathematical reason is error decorrelation: if two models make errors on different samples (because they use different backbones, resolutions, or augmentation levels), averaging their logits reduces total error even if each individual model is weaker. This is exactly what the LOGER paper proved: "because the two branches differ in both granularity and backbone, their errors are largely decorrelated, a property that logit-space fusion exploits for more robust prediction."arxiv+2
What to actually do now, step by step
Week 1:
Install gasbench locally: pip install -e gasbench/.github
Run gasbench run --image-model ./baseline/ --small on a simple ViT-base baseline to understand the submission format and benchmark loop.github
Download the GAS-Station image dataset and 1–2 public benchmarks (FF++, Celeb-DF-v2).github+1
Week 2:
Fine-tune CLIP ViT-L/14 using LayerNorm-only tuning (GenD pattern). This is your first serious model. Freeze everything except LayerNorm, add L2 normalization, train with Focal Loss and AdamW + cosine schedule.cmp.felk.cvut+1
Validate locally with gasbench --full against public datasets only. Track both MCC and Brier separately.github
Apply temperature scaling post-training on a held-out validation split.eng.biu+1
Week 3:
Add the patch-level local branch (LOGER pattern): split image to patches, classify each, top-k pool, fuse with global branch in logit space.arxiv
Add hierarchical degradation augmentation: 4 difficulty levels of blur, noise, JPEG, crop combinations.arxiv
Add SWA at the end of training.arxiv
Week 4:
Build a second backbone model — either DINOv3-Large (if GPU allows) or EVA-CLIP with LoRA.arxiv
Ensemble the two models in logit space.arxiv+1
Run gasbench --full on the ensemble, confirm it passes the 80% entrance threshold comfortably.github
Package as safetensors, push with gascli d push --image-model.github
The number that matters
For your sn34_score, you are trying to maximize MCCnorm1.2×Briernorm1.8\sqrt{MCC_{norm}^{1.2} \times Brier_{norm}^{1.8}}MCCnorm1.2​×Briernorm1.8​​. The Brier exponent is higher than MCC's (β=1.8>α=1.2\beta = 1.8 > \alpha = 1.2β=1.8>α=1.2), which means calibration quality matters slightly more than discrimination quality in the final score. That is the primary reason why every technical decision above — Focal Loss, temperature scaling, logit-space fusion — explicitly targets calibration quality and not just raw classification accuracy.icml+2
# Bittensor Validator & Miner Code Deep Dive: Best Subnets to Learn From
**Updated: April 2026** | Focused on real repo code, evaluation logic, and what to study to become a strong miner or validator — especially relevant if you want to improve or contribute to StreetVision-style CV subnets.

***
## The Universal Bittensor Validator Loop — Read This First
Every subnet validator runs the same four-step code cycle regardless of domain. Understanding this template is the single most important prerequisite before reading any subnet-specific code.[1][2]

```
forward() → reward() / get_rewards() → update_scores() → set_weights()
```

**Step 1 — `forward()`:** The validator queries miners using `self.dendrite`. It sends a synapse (a protocol object defining the challenge), collects responses, and calls the reward function.[2][1]

**Step 2 — `reward()` / `get_rewards()`:** Domain-specific evaluation logic. This is the function you actually care about. It takes query-response pairs and returns a numpy array of float scores, one per miner UID. This is where each subnet differs completely from every other subnet.[2]

**Step 3 — `update_scores()`:** The new reward array is blended into an exponential moving average of past scores. This is why consistency beats single-shot performance — a miner who performs well over many epochs accumulates a higher average than one who spikes once.[3][1]

**Step 4 — `set_weights()`:** On every tempo (roughly every 100 blocks, configurable per subnet), the validator calls `subtensor.set_weights(netuid=..., uids=..., weights=normalized_scores)` to commit its weight vector to the blockchain. Yuma Consensus then aggregates all validators' weight vectors into final miner incentives.[4][5][6]

The canonical base class is `BaseValidatorNeuron` in `opentensor/bittensor-subnet-template`. Every real subnet extends this class and overrides `forward()` with domain logic.[7][1]

```python
# The boilerplate every subnet uses — from opentensor/bittensor-subnet-template
class MyValidator(BaseValidatorNeuron):
    async def forward(self):
        # 1. Query miners
        responses = await self.dendrite(
            axons=[self.metagraph.axons[uid] for uid in miner_uids],
            synapse=MyChallenge(data=challenge_data),
            timeout=12.0
        )
        # 2. Compute rewards (domain-specific)
        rewards = get_rewards(self, query=challenge_data, responses=responses)
        # 3. Update rolling scores
        self.update_scores(rewards, miner_uids)
        # set_weights() is called automatically by BaseValidatorNeuron on tempo
```

The validator earns dividends (41% of subnet emissions to validators) in proportion to how closely its weight vector aligns with the Yuma consensus — the stake-weighted median across all validators. This is why weight-copying exists as an exploit: a lazy validator can earn by just copying the top validator's weights without doing real evaluation.[5][8][9]

***
## Validator Permit Requirements
Before you can submit weights, you need a **validator permit**. The permit algorithm runs every epoch:[6]

1. Only neurons with `stake_weight >= 1000` are considered.
2. The top 64 by stake weight get permits.
3. Recalculated every epoch based on live stake distribution.

Key metrics on Taostats to watch for your validator UID:[6]

| Metric | What it means |
|---|---|
| `VTRUST` | How closely your weights match consensus. Near 1.0 = good alignment. |
| `VPERMIT` | Whether you currently hold a validator permit (`*` = yes). |
| `DIVIDENDS` | Your share of the 41% validator emission pool. |
| `CONSENSUS` | Your consensus score — the network's trust in you as a validator. |

***
## The Best Subnets to Learn From (Ranked by Code Quality & Clarity)
### 🥇 1. BitMind (SN34) — Best Code for Learning Validator Eval Logic
**GitHub:** `BitMind-AI/bitmind-subnet`

BitMind has one of the clearest, most instructional validator implementations of any subnet. The latest 2026 version (GAS — Generative Adversarial Subnet) has been completely restructured and is significantly more educational than earlier versions.[10][11]

#### What the validator code does

The validator handles two miner types simultaneously:[12][10]

**For discriminative miners (detectors):**
- Sends single-image challenges every 30 seconds
- Each image has a **50/50 chance of being real or AI-generated** — this is critical because it prevents the trivial strategy of always predicting "fake"
- Scores via the **`sn34_score`** metric, which is a **geometric mean of MCC and Brier score**[12]

```python
# The sn34_score formula (from BitMind repo)
# MCC = Matthews Correlation Coefficient (measures binary classification quality)
# Brier = Brier score (measures probability calibration)
sn34_score = sqrt(MCC * (1 - Brier))
```

**Why this is the best scoring metric to study:** MCC alone rewards classification accuracy but ignores calibration. Brier alone rewards probability calibration but ignores label accuracy. Their geometric mean forces a model to be both accurate AND well-calibrated simultaneously. This is much harder to game than raw accuracy.[10][12]

**For generative miners (fakers):**
- Validators send prompts and check if the synthetic media fools the discriminative miners
- Generative miners earn for successful deception — creating an adversarial arms race[11][10]

#### Full evaluation metrics implemented in BitMind
- **MCC** (Matthews Correlation Coefficient) for binary classification[13][10]
- **AP** (Average Precision) for ranking performance[13][10]
- **Accuracy** for basic detection rate[10][13]
- **EER** (Equal Error Rate) for threshold optimization[13][10]
- **Separate real vs. fake accuracy tracking** — prevents a model from being biased toward one class[10][13]

#### What to study in the repo
- `neurons/validator.py` — the `forward()` function is described as "elegantly simple" — a good entry point
- `bitmind/validator/reward.py` — the actual `sn34_score` computation
- `bitmind/validator/config.py` — where models and datasets are configured, important for understanding how the challenge pool is built

#### Connection to StreetVision
StreetVision uses nearly the same architecture: balanced real/synthetic challenges, binary classifier miners, validators that score based on detection accuracy. The difference is the domain (roadwork detection vs. deepfake detection). If you want to improve StreetVision, reading BitMind's reward.py is the highest-leverage thing you can do. BitMind's `sn34_score` is strictly better than raw accuracy as a scoring function and could be directly adapted for StreetVision.[14][12]

***
### 🥈 2. Score Vision (SN44) — Best Code for Learning CV Validation at Scale
**GitHub:** `score-technologies/score-vision`

Score's validation system is the most technically sophisticated lightweight CV validator on Bittensor. Its core innovation is validating video outputs **without watching the full video** — a 10× reduction in validator compute cost.[15][16]

#### The two-stage lightweight validation pipeline

**Stage 1 — Frame Filtering & Keypoint Validation:**
- Frames are filtered using pitch/scene detection
- Global scoring evaluates keypoint accuracy across three dimensions: **stability, plausibility, and reprojection error**
- Reprojection error is the 3D computer vision technique of projecting estimated 3D points back to 2D and measuring how far they land from the original detected points — a low reprojection error proves geometric consistency[16][15]

**Stage 2 — Semantic BBox Assessment (CLIP-based):**
- Selected frames are validated via a CLIP model checking whether bounding boxes are correctly labeled as player, ball, referee, or goalkeeper
- Returns a **confidence-weighted quality score**[15][16]

#### The GS-HOTA metric

The core evaluation metric is **GS-HOTA (Game State Higher Order Tracking Accuracy)**:[16][15]

\[ \text{GS-HOTA} = \sqrt{\text{Detection} \times \text{Association}} \]

- **Detection:** Measures object detection accuracy — did you find the right objects?
- **Association:** Measures tracking consistency — are the same objects correctly linked across frames?

The geometric mean ensures both dimensions must be strong. A tracker that detects perfectly but re-identifies players inconsistently scores the same as one that does the opposite.

#### What makes Score's validator code uniquely valuable to study
- It is the **only vision subnet** with a published research paper on its validation methodology
- Its approach of separating "frame sampling" from "full scoring" is directly applicable to any video or image pipeline, including StreetVision
- The CLIP + Homography scoring system (deployed in early 2025) shows how to use a foundation model for semantic verification without fine-tuning[17]

#### What to study in the repo
- `validator/evaluation/calculate_score.py` — the GS-HOTA computation and weight normalization
- The CLIP-based semantic checker (described in docs as the second validation stage)
- The frame sampler — shows how to get a statistically reliable quality signal from a small fraction of frames

***
### 🥉 3. Vidaio (SN85) — Best Code for Learning Perceptual Quality Evaluation
**GitHub:** `vidaio-subnet/vidaio-subnet`

Vidaio has the most instructional implementation of **perceptual quality scoring** — the category of metrics that matters most for any vision subnet doing reconstruction, upscaling, compression, or generation.[18][19]

#### The two-synapse validator design

Vidaio's validator is split into two completely different query types, each with its own scoring function — the clearest example of this design pattern on Bittensor:[20][18]

**Synthetic Query (ground-truth scoring):**
```
1. Take known high-resolution clip
2. Deliberately downscale it to low resolution
3. Send low-res version to miners
4. Miners upscale back to high resolution
5. Validator computes VMAF + PIE-APP between miner output and original
```

**Organic Query (no-reference scoring):**
```
1. Real user uploads video
2. Validators chunk it, distribute to miners
3. Miners process, return result
4. Validator scores with ClipIQA+ (no original needed)
5. Results assembled and returned to user
```

#### The three perceptual metrics you must understand

**VMAF (Video Multi-method Assessment Fusion)** — Netflix's Emmy-winning perceptual quality standard:[21][22]
- Uses VIF (Visual Information Fidelity), ADM (Additive Distortion Measurement), and motion features
- Feeds these into an SVM regressor trained on human perceptual ratings
- CUDA-accelerated VMAF in VMAF 3.0 offers 4.4× throughput and 37× lower latency at 4K
- A PyTorch implementation (`alvitrioliks/VMAF-torch`) allows VMAF to be used as a differentiable training loss[23][22]

**PIE-APP** — Perceptual Image-Error Assessment through Pairwise Preference: frame-level perceptual comparison metric that complements VMAF for static artifacts.[18]

**ClipIQA+** — A CLIP-based no-reference image quality assessor. Works when you have no ground-truth reference. Score of 0.4697 (Vidaio) vs. 0.4658 (Topaz Labs) demonstrates it can differentiate production-quality upscalers.[20]

#### What to study in the repo
- `incentive_mechanism.md` in HuggingFace docs — the clearest explanation of how VMAF/PIE-APP map to weights
- The two-synapse pattern (Synthetic + Organic) is the architectural design to copy for any subnet that wants both test-set quality AND real-world usage metrics
- The `AlphaBond` collateral system (in the economics docs) shows how to add financial accountability for high-stakes miners

#### Vidaio's economics warning
A TAO Desk analysis from April 2026 noted that Vidaio restricted emissions to the **top 50 mining keys** — a deliberate design choice that concentrates rewards on best performers. This means the top-50 threshold is the real competition bar, not just "be better than average."[24]

***
## How Templar (SN3) Scores Validators — The Most Advanced Weight-Setting Code
Even though Templar is deprecated, its weight-setting documentation is the most detailed on the entire network and is worth reading as a reference:[25]

The Templar validator uses four score types combined into a final weight:

| Score Type | What it measures | How computed |
|---|---|---|
| Gradient Scores | Quality of the miner's gradient contribution | Loss reduction after applying gradient to validation data |
| Sync Scores | Model synchronization | Cosine similarity of miner's model to the global checkpoint |
| Binary Indicator | Consistency tracking | Boolean: did this miner contribute positively this window? |
| Final Score | Yuma input | Weighted combination of above three, then min-power normalization |

**Min-power normalization** (Templar's method for converting scores to weights):[25]
```python
# After calculating final scores for each miner:
# 1. Compute min-power: subtract minimum, apply power transformation
# 2. Normalize to sum to 1.0
# 3. Submit as weights to Subtensor via set_weights()
```

This normalization approach prevents any single outlier from dominating all rewards and is directly adaptable to other subnets.

***
## What Makes the Best Validator — A Framework
Based on all repo analysis, the best validators share five design principles:
### 1. Balanced challenges (prevent trivial strategies)
BitMind's 50/50 real/fake split is the textbook example. StreetVision does the same for roadwork vs. non-roadwork. If challenges aren't balanced, a miner can earn by always predicting the majority class.[10][14]
### 2. Ground-truth-anchored scoring
Zeus uses ERA5 reanalysis data. Score uses SoccerNet game state annotations. Vidaio uses original high-res video as the synthetic query reference. NOVA uses PSICHIC as a deterministic oracle. The pattern: **validators should never rely on subjective human scoring for continuous operation**.[3]
### 3. Exponential moving average (consistency over spikes)
Every `BaseValidatorNeuron` subclass calls `self.update_scores(rewards, miner_uids)` which maintains a rolling EMA. This is the mechanism that makes long-term performance matter more than single-round performance.[1][3]
### 4. Anti-gaming mechanics
- BitMind: balanced 50/50 challenges prevent class-bias strategies[10]
- NOVA: duplicate invalidation, Shannon diversity enforcement[26]
- Vidaio: top-50 emission restriction cuts off low-effort miners[24]
- Score: challenges are allocated by deterministic hash of epoch + miner UID (prevents cherry-picking)[15]
### 5. Separation of synthetic and organic evaluation
Vidaio's two-synapse design is the gold standard: synthetic queries with known ground truth for reliable scoring, organic queries from real users for production accountability. A subnet that only uses synthetic challenges risks miners overfitting to the test distribution.[18]

***
## Best Miner Code to Study — What the Top Miners Do Differently
### BitMind Miner Architecture (2026 GAS version)
The new GAS design reduced capital requirements significantly: discriminative miners no longer need to host hardware for live validator traffic. Instead they **push ONNX model files** via `gascli discriminator push --onnx-dir /path/to/models`. This is a key architectural shift — your model is evaluated offline rather than served live.[10]

```bash
# Start discriminative miner (BitMind GAS)
source .venv/bin/activate
gascli discriminator push --onnx-dir /path/to/models \
    --wallet-name default \
    --hotkey-name default
```

Top discriminative miner strategy: build an **ensemble of diverse models** (different architectures, trained on different synthetic media types) rather than a single larger model. BitMind's CAMO system does this at the validator level — you can mirror it at the miner level to get more stable scores across diverse challenges.[27]
### Score Miner Architecture
The base model provided is a Random Forest classifier. Top miners replace it with custom CV models. The 12-second response deadline is a hard constraint — any model that can't return a response in 12 seconds earns zero for that challenge regardless of accuracy.[15][28]

The streak multiplier means that consistency is worth more than raw accuracy:
- A miner at 70% accuracy on a 20+ streak earns **2× more** than an equally accurate miner with no streak
- Implication: once you have a good model, **do not break its consistency** by deploying untested updates
### Vidaio Miner Architecture
The core upscaling pipeline uses ESRGAN variants and Video2X frameworks as the starting point. The AlphaBond enterprise track requires posting ALPHA token collateral, but gives access to higher-value organic jobs. For a beginner, start with synthetic queries (no collateral needed) before applying for the enterprise track.[18][20]

***
## The StreetVision Connection — What to Apply There
StreetVision (`natixnetwork/streetvision-subnet`) is architecturally closest to BitMind:[14]

- **Miners:** Binary classifiers predicting roadwork vs. no-roadwork as a float in[29]
- **Validators:** Balanced real + synthetic image challenges, continuously updated dataset pools
- **Scoring:** Accuracy-based, similar to BitMind's historical accuracy tracking

The key improvements you could suggest or implement, drawing from these repos:

| Improvement | Source | What it adds |
|---|---|---|
| Replace raw accuracy with `sn34_score` (MCC × Brier geometric mean) | BitMind[12] | Forces calibrated probabilities, not just binary labels |
| Add separate real-class and synthetic-class accuracy tracking | BitMind[10] | Detects class-biased models that only predict one class |
| Add exponential moving average to miner scores | BaseValidatorNeuron template[1] | Rewards consistency over single-round luck |
| Add synthetic + organic query split | Vidaio[18] | Test-set performance + real-world production accountability |
| Implement CLIP-based semantic checker | Score Vision[16] | Lightweight quality verification without manual labels |
| Add anti-gaming: challenge allocation by deterministic hash | Score Vision[15] | Prevents miners from detecting and cherry-picking easy challenges |

***
## Quick Decision: Which Role to Start With
| Role | Entry barrier | Capital needed | What you learn | Time to first reward |
|---|---|---|---|---|
| **Miner** | Low | TAO reg fee only | ML model building, optimization loops, inference | Same epoch if model scores well |
| **Validator** | High | 1000+ stake weight + top-64 position | Full Bittensor protocol, incentive design, consensus | After permit granted |

Given that you already have a StreetVision miner running: the fastest path to improving it is studying BitMind's `reward.py` (replace raw accuracy with `sn34_score`) and Score's `calculate_score.py` (add consistency-weighted scoring and anti-cherry-pick challenge allocation). Both repos are MIT-licensed and open for contribution.[14]

To eventually become a validator, the learning path is:
1. Run a miner on 1–2 subnets to understand the protocol end-to-end
2. Study `BaseValidatorNeuron` in `opentensor/bittensor-subnet-template`
3. Accumulate stake weight (either by earning as a miner or staking TAO)
4. Run a validator on a smaller subnet first to build VTRUST before attempting high-competition subnets