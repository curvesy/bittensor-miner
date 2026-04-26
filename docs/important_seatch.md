# BitMind SN34 — Complete Discriminative Miner Plan 2026
## Executive Summary
BitMind Subnet 34 (SN34) on Bittensor runs the **Generative Adversarial Subnet (GAS)** architecture, where **discriminative miners** submit detection models and **generative miners** produce adversarial synthetic media to challenge them. Validators act as referees, batch-evaluating every submitted model against a continuously refreshed corpus of real, synthetic, and semisynthetic media, then distributing TAO rewards using a **Winner-Takes-All (WTA)** mechanism with a decaying threshold. The key insight for a miner wanting to be competitive in 2026: **the default models in the repo will not win**. Winning requires training custom models, understanding the exact scoring formula, passing the entrance exam, and iterating faster than other miners as the benchmark data refreshes weekly.[1][2][3][4][5]

***
## Part 1: How the System Actually Works
### The Two Types of Miners
**Discriminative miners (your path):** Submit AI detection models that classify media as real, synthetic, or semisynthetic. Rewarded purely on accuracy against the benchmark — not on speed, hardware, or who registers first. This is a critical change from the old SN34 where miners ran live hardware servers.[6][5]

**Generative miners:** Submit AI-generated synthetic images, videos, and audio that are designed to fool the current best discriminative models. If their fakes fool the top detectors, they earn higher rewards. They must use C2PA-compliant generative pipelines, as validators verify provenance metadata to prevent cheating.[2][4]

You are building a **discriminative miner**. Your job: submit better detection models than everyone else.
### The GAS Adversarial Loop
The full loop works like this:[2][4]

1. Generative miners receive prompts from validators (e.g., "generate a realistic video of a person speaking with a mario-kart t-shirt").
2. Generative miners produce synthetic media using SOTA generative models.
3. That synthetic data, once verified by validators, is added to the **GAS-Station dataset** on Hugging Face — continuously refreshing the benchmark corpus.
4. Discriminative miners submit detection models.
5. Validators batch-evaluate every discriminative model against the current corpus, including fresh adversarial data from step 3.
6. Scores are computed and the WTA mechanism distributes TAO rewards.
7. Every week, the top detection models are selected and integrated into BitMind's live enterprise detection API.[4]

This means **your competition gets harder automatically** as generative miners improve. A model that was competitive six weeks ago may be weak against the newest adversarial samples today.
### The Scoring Formula
Your score is `sn34_score`, computed as the **geometric mean of MCC and Brier score**:[7][3]

- **MCC (Matthews Correlation Coefficient):** Measures classification quality across all three classes. Ranges from -1 to +1. High MCC means your model correctly separates real, synthetic, and semisynthetic media even on imbalanced class distributions.
- **Brier score:** Measures calibration — how well your probability outputs actually reflect true likelihood. A model that says "99% synthetic" when it is wrong is punished more heavily than one that says "70% synthetic". Lower Brier is better; the formula inverts it so higher is better.
- **Geometric mean:** You need **both** high MCC and well-calibrated probabilities. A model that gets MCC right but has terrible confidence calibration scores poorly. A model that is well-calibrated but detects poorly scores poorly. You must win on both dimensions simultaneously.[3]

Reward weighting by modality: **60% image, 40% video**. Audio modality rewards were being developed; check the latest docs before building an audio model.[7]
### The WTA Decaying Threshold
SN34 uses a **Winner-Takes-All (WTA)** mechanism, not a proportional reward curve. When a model surpasses the current best score `S`, a temporary boost raises the threshold to `S + boost`. That threshold then decays toward `S + ε` over time (approximately 140 epochs ≈ 1 week), ensuring subsequent improvements must still be meaningful.[2]

**What this means in practice:** The top discriminative miner earns the majority of discriminative mining rewards. The gap between first place and second place is large. To earn well, you need to actually beat the current leader, not just be above average.
### One Model Per Modality Per Hotkey
The subnet enforces a strict rule: **one model per modality per hotkey**. You can submit one image model, one video model, and one audio model. Submitting a new model replaces the old one. You cannot run two image models simultaneously from the same hotkey.[3]

***
## Part 2: The Data — What You Train On and What Validators Test Against
### GAS-Station: The Live Adversarial Benchmark
The primary benchmark corpus lives at **huggingface.co/gasstation**. As of April 2026, it contains 8 datasets and updates continuously as generative miners contribute new synthetic media. Key datasets include:[4]

- `gasstation/gs-images-v3` — adversarial synthetic images generated by top generative miners
- `gasstation/gs-videos-v3` — adversarial synthetic videos (5.07 GB first 5 GB, ~5,607 total rows estimated)[8]
- Additional semisynthetic and real datasets

This data is **what validators use to test you**. Downloading and training on it regularly is essential to stay competitive.
### Full Training Dataset: Images (~15–25M samples)
The full gasbench config (from `BitMind-AI/gasbench`) pulls from dozens of sources. Key image datasets:[4]

**Synthetic images:**
- `gasstation/gs-images-v2` and v3 — most important, adversarially generated
- `bitmind/Dalle-3-1M` — 1M+ DALL-E 3 generated images
- `bitmind/JourneyDB` — Midjourney generated
- `bitmind/GenImage_MidJourney` — GenImage MidJourney split
- `bitmind/SyntheticFacesHQ` — SFHQ synthetic faces
- `bitmind/FakeClue` — FakeClue variants including chameleon
- `bitmind/klingai-images` — Kling AI generated images
- `jackyhate/text-to-image-2M` — 2M text-to-image pairs
- `bitmind/bm-aura-imagegen`, `bitmind/bm-imagine` — additional generators
- `Andrew613/PICA-100K`, `bitmind/Nano-banana-150k` — smaller curated sets
- `runwayml/stable-diffusion-*`, `black-forest-labs/FLUX.1-dev`, `deepseek-ai/Janus-Pro-7B`, `Corcelio/mobius`, `SG161222/RealVisXL_V4.0`, `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` — additional model-specific sets[9]

**Real images:**
- `nlphuji/flickr30k` — 30k real Flickr images
- `drawthingsai/megalith-10m` — ~10-12M real photos from Flickr (largest contributor)
- `bitmind/celeb-a-hq`, `bitmind/ffhq-256` — high-quality face datasets
- `bitmind/MS-COCO-unique-256`, `bitmind/open-image-v7-256` — broad scene datasets
- `bitmind/bm-eidon-image` — real images
- `detection-datasets/fashionpedia` — fashion images
- And many more: caltech-256/101, dtd-textures, idoc-mugshots, cosyn-400k, wikiart, medvision, food101, mmmu, pubmedvision, OpenScene

**Semisynthetic images (AI-modified real):**
- `bitmind/face-swap` — face-swap manipulations
- `Rapidata/bananamark-dataset` — broad manipulation benchmark
- Lykon dreamshaper inpainting samples[9]
### Full Training Dataset: Videos (~100K–500K+ clips)
**Synthetic videos:**
- `gasstation/gs-videos-v3` — newest adversarial videos (top priority)[8]
- `bitmind/klingai-videos` — Kling AI generated videos
- `bitmind/VidProM` — VideoProM dataset
- `bitmind/aislop-videos` — AI slop video set
- `bitmind/aura-video` — Aura video generation
- `hi-paris/FakeParts` — FakeParts dataset
- `faridlab/deepaction_v1` and variants — DeepAction

**Real videos:**
- `bitmind/bm-eidon-video`
- `Pai3dot14/Moments_in_Time_Raw_50k` — 50K+ real moment clips
- `bitmind/UCF101Fullvideo` — UCF101 full videos
- physics-101, soccernet, and others

**Semisynthetic videos (face-swapped or inpainted):**
- `bitmind/semisynthetic-video`
- dfd-fake, lovora-fake variants[4]
### Full Training Dataset: Audio
**Real audio:**
- `fixie-ai/common_voice_17_0` — Common Voice 17.0 (~31,000 hours, millions of clips)
- `speechcolab/gigaspeech` — GigaSpeech (10,000 hours)
- `MLCommons/peoples_speech` — People's Speech
- `facebook/voxpopuli` — VoxPopuli
- ami-corpus, crema-d

**Synthetic audio:**
- `DeepFake-Audio-Rangers/Arabic_Audio_Deepfake`
- ElevenLabs variants (multiple sources)
- `ash56/ShiftySpeech` — ShiftySpeech (~3,000 hours equivalent)
- emovoice-db, ultravoice-cjk[4]
### BitMind Official Benchmarks
In addition to GAS-Station training data, BitMind maintains separate holdout benchmarks:[9]

- `bitmind/bm-image-benchmarks` — official image benchmark, 15,310 rows (727 MB), generated by models including FLUX.1-dev, Janus-Pro-7B, RealVisXL_V4.0, Stable Diffusion variants, DeepFloyd IF, Mobius, and others. This is the dataset the entrance exam uses for images.
- Equivalent benchmarks exist for video (bm-video-benchmarks) and audio (bm-audio-benchmarks).

**Validators refresh their corpus weekly**, using new GAS-Station data plus these official benchmarks plus user-contributed holdout data from the BitMind app and browser extension.[3][4]

***
## Part 3: The Best Model Setup in 2026
### Absolute Best: Dual DINOv3-7B Expert Ensemble
The strongest 2026 evidence from the NTIRE 2026 Challenge on Robust AI-Generated Image Detection (94 teams, CVPR 2026) shows the top solution is a **dual-expert ensemble of two fully fine-tuned DINOv3-7B models**:[10]

- **Expert 1:** DINOv3-7B, full fine-tune, **high-resolution specialist** (~512×512 or higher)
- **Expert 2:** DINOv3-7B, full fine-tune, **robustness specialist** trained with heavier distortion curriculum
- **Inference:** Weighted ensemble of both experts + test-time augmentation (TTA)[10]

DINOv3 is Meta AI's August 2025 model trained on 1.7 billion images via pure self-supervised learning (no text labels), available in ViT-S/14, ViT-B/14, ViT-L/14, ViT-H/14, and ViT-7B sizes. DINOv3 wins for deepfake detection because it was trained with **Gram anchoring**, which stabilizes patch-level features at high resolution — critical for detecting local artifacts like boundary inconsistencies, compression traces, and texture irregularities that distinguish real from synthetic media.[11]

The NTIRE 2026 top teams explicitly compared DINOv3 against EVA-02-Large, EVA-Giant, SigLIP2-Giant, and MetaCLIP2-Giant and chose **DINOv3-7B** as the dominant backbone.[10]
### Realistic High-End Setup (if 7B is too expensive)
If DINOv3-7B is outside your compute budget, the next best setup is:

- **Expert 1:** DINOv3-Large (300M params), full fine-tune, standard resolution
- **Expert 2:** DINOv3-Large, full fine-tune, higher resolution or different augmentation policy
- **Expert 3 (optional):** CLIP ViT-L/14 with LayerNorm-only fine-tuning for heterogeneity[12][13]
- **Fusion:** Weighted logit averaging + temperature scaling for calibration[10]
### Why Full Fine-Tune, Not LoRA
The second-place NTIRE 2026 team explicitly used **full-parameter fine-tuning** rather than LoRA or linear probing because "the gap between VFM pre-training objective and forensic binary classification is large enough that partial adaptation tends to underfit forgery-relevant cues." For BitMind specifically, the 3-class output (real/synthetic/semisynthetic) is far from DINOv3's pre-training objective, making full fine-tune essential for competitive performance.[14]
### Output Format: 3-Class Probability Vector
Your model **must** return a 3-class probability vector: `[p_real, p_synthetic, p_semisynthetic]`. Specifically:[1]

- **Real** (label 0): Authentic media not touched by AI
- **Synthetic** (label 1 or -1): Fully AI-generated media
- **Semisynthetic** (label -1 or 2): AI-modified media (face swaps, inpainting, spatial manipulation — not temporal)

If you return only a binary response (a float or a 2-element vector), you get **partial credit only**. For maximum reward, always output the full 3-class softmax vector.[1]
### Model File Format
Submit models in **Safetensors format** (`.safetensors`). ONNX is deprecated. Convert your trained PyTorch model with:[3]

```python
from safetensors.torch import save_file
save_file(model.state_dict(), "image_model.safetensors")
```

***
## Part 4: Step-by-Step Action Plan
### Phase 1 — Setup and Orientation (Days 1–5)
**Day 1: Clone the repo and understand the structure**
```bash
git clone https://github.com/bitmind-ai/bitmind-subnet.git && cd bitmind-subnet
conda create -y -n bitmind python=3.10
conda activate bitmind
export PIP_NO_CACHE_DIR=1
chmod +x setup.sh
./setup.sh
```

**Day 2: Read these files in order**
1. `README.md` — high-level overview
2. `docs/Mining.md` — miner task definition, output format, registration steps
3. `docs/Incentive.md` — scoring formula and WTA mechanism
4. `docs/Validating.md` — how validators evaluate you (read this to understand what you're scored against)
5. `neurons/miner.py` — the example miner neuron (understand the interface, not the default model)
6. `bitmind/protocol.py` — `ImageSynapse` and `VideoSynapse` classes (your input/output contract)

**Day 3: Set up your wallet and `.env.miner`**
```bash
cp .env.miner.template .env.miner
# Fill in: wallet name, hotkey name, axon port, axon IP
```

Verify your axon port is open before spending TAO:
```bash
curl your_ip:your_port
```

**Day 4–5: Download and explore the training data**
```python
from datasets import load_dataset
# Start with the official benchmark — this is what you'll be tested against
ds = load_dataset("bitmind/bm-image-benchmarks", "split_20250821_110436")

# Download GAS-Station adversarial images
ds_gas = load_dataset("gasstation/gs-images-v3")

# Download real images
ds_real = load_dataset("drawthingsai/megalith-10m")  # largest real set
```

Understand the label schema: `label = 0` for real, `label = -1` for synthetic in the benchmark format.[9]

***
### Phase 2 — Train Your Image Model (Days 6–16)
**Day 6–7: Build the 3-class data pipeline**

Combine real, synthetic, and semisynthetic data with clear label mapping:

```python
# Label mapping for your training pipeline
# 0 = real, 1 = synthetic, 2 = semisynthetic
REAL_DATASETS = [
    "drawthingsai/megalith-10m",
    "nlphuji/flickr30k",
    "bitmind/celeb-a-hq",
    "bitmind/ffhq-256",
    "bitmind/MS-COCO-unique-256",
    "bitmind/open-image-v7-256",
]
SYNTHETIC_DATASETS = [
    "gasstation/gs-images-v3",  # adversarial — highest priority
    "bitmind/Dalle-3-1M",
    "bitmind/JourneyDB",
    "bitmind/klingai-images",
    "jackyhate/text-to-image-2M",
]
SEMISYNTHETIC_DATASETS = [
    "bitmind/face-swap",
    "Rapidata/bananamark-dataset",
]
```

Apply balanced sampling: 33% real, 33% synthetic, 33% semisynthetic per batch — imbalanced classes hurt MCC.

**Day 8–9: Distortion augmentation pipeline**

Validators apply random distortions before scoring. Your model must be robust to:[6][3]
- JPEG compression (quality 30–90)
- Gaussian blur (σ 0.5–3.0)
- Gaussian noise (σ 5–30)
- Resize + re-encode at various resolutions
- Brightness/contrast jitter
- Random crops

```python
from torchvision import transforms
import torch

train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
    # Add JPEG compression simulation during training
])

def random_jpeg_compress(img, quality_range=(30, 90)):
    import io
    quality = torch.randint(*quality_range, (1,)).item()
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf)
```

**Day 10–14: Train Expert 1 — DINOv3-Large High-Resolution**

```python
import torch
import torch.nn as nn
from transformers import AutoModel

class DINOv3Discriminator(nn.Module):
    def __init__(self, model_name="facebook/dinov3-large", num_classes=3):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )

    def forward(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values)
        # Use [CLS] token
        cls_output = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_output)
        return logits

model = DINOv3Discriminator()
# Full fine-tune — do NOT freeze backbone
for param in model.parameters():
    param.requires_grad = True

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
# Use CrossEntropyLoss for 3-class output
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```

Train at 288×288 resolution for Expert 1 (standard resolution).

**Day 15–16: Temperature scaling for calibration**

After training, add temperature scaling to maximize Brier score — critical for `sn34_score`:[3]

```python
class TemperatureScaler(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x):
        logits = self.model(x)
        return logits / self.temperature

# Calibrate on validation set
def calibrate(model, val_loader):
    scaler = TemperatureScaler(model)
    optimizer = torch.optim.LBFGS([scaler.temperature], lr=0.01, max_iter=50)
    nll_criterion = nn.CrossEntropyLoss()
    def eval_():
        optimizer.zero_grad()
        logits = scaler(val_inputs)
        loss = nll_criterion(logits, val_labels)
        loss.backward()
        return loss
    optimizer.step(eval_)
    return scaler
```

***
### Phase 3 — Local Benchmark and Entrance Exam (Days 17–19)
**Day 17: Run local benchmark before registering**

Use `gascli` to reproduce the exact entrance exam:[15]
```bash
gascli miner benchmark --image-model /path/to/image_model.safetensors
```

You need to pass the entrance exam with **≥80% accuracy** before deeper evaluation begins. If you fail, the submission is rejected and you receive a pass/fail plus metrics so you know where to improve.[16]

**Day 18: Register on testnet first**
```bash
# Get testnet TAO from Bittensor Discord's "Requests for Testnet Tao" channel
btcli s register \
  --netuid 168 \
  --wallet.name [your_wallet] \
  --wallet.hotkey [your_hotkey] \
  --subtensor.network test
```

**Day 19: Push to testnet and monitor**
```bash
# Push your image model
gascli discriminator push \
  --image-model /path/to/image_model.safetensors \
  --wallet-name default \
  --hotkey-name default

# Or using the Python script
python neurons/discriminator/push_model.py \
  --safetensors-dir /path/to/models \
  --wallet-name default \
  --hotkey-name default
```

Monitor your scores via the Weights & Biases leaderboard linked in the BitMind documentation. Check your MCC and Brier scores separately, not just the combined `sn34_score`. Fix the weaker metric first.

***
### Phase 4 — Mainnet Registration and Iteration (Days 20–21+)
**Day 20: Register on mainnet**
```bash
btcli s register \
  --netuid 34 \
  --wallet.name [your_wallet] \
  --wallet.hotkey [your_hotkey] \
  --subtensor.network finney
```

**Important:** Registering burns TAO. The fee fluctuates dynamically. Make sure your axon port is accepting traffic before registering (`curl your_ip:your_port`).

**Day 21: Push your best model to mainnet**
```bash
gascli discriminator push \
  --image-model /path/to/image_model.safetensors \
  --wallet-name default \
  --hotkey-name default
```

**No server required:** After pushing, validators run your model on their infrastructure. You do not need to keep a server running for discriminative mining. You just need to push better models regularly.[6][5]

**Ongoing: Train Expert 2 and the video model**

After your image model is live and earning on mainnet:
- Train **Expert 2** (DINOv3-Large at 448×512, robustness-focused with heavier distortion curriculum)
- Start building your **video model** using the temporal datasets (`gasstation/gs-videos-v3`, `bitmind/semisynthetic-video`, etc.)
- Video architecture should add a temporal module (e.g., TimeSformer, or a lightweight temporal attention layer on top of per-frame DINOv3 features)
- Push updated models every 1–2 weeks as you improve

***
## Part 5: Your Competitors and How to Beat Them
### Who You Are Competing Against
BitMind runs up to 256 miner UIDs on mainnet. Your direct competitors are all discriminative miners who have submitted image and video detection models. As of the podcast and public data from 2025–2026, BitMind's best detection accuracy sits around **88% for images** with the top miners driving that number higher.[17][18]

The WTA mechanism means the top miner earns the bulk of discriminative mining rewards, with a reported range of **$50–$100/day for top performers** with potential to scale significantly higher if a winner-takes-all dynamic solidifies (as mentioned in comparison to Ridges/SN62's WTA model).[19][20]
### How to Actually Beat the Competition
The single most important advantage is **data recency**. GAS-Station refreshes weekly with new adversarial samples from generative miners. A miner who downloads and retrains on the newest data every week will outperform a miner who trained once and never updated.[3][4]

| Competitive Lever | What It Does | Implementation |
|---|---|---|
| **Fresh GAS-Station data** | Models the newest adversarial techniques competitors miss | Download `gasstation/gs-images-v3` weekly and fine-tune on new batches |
| **3-class vs binary output** | Partial credit penalty for binary-only miners | Always output `[p_real, p_synthetic, p_semisynthetic]` |
| **Temperature calibration** | Improves Brier score, which feeds directly into `sn34_score` | Post-train temperature scaling on held-out validation set |
| **Distortion curriculum** | Robustness against validator augmentations | Train with JPEG compression, blur, noise, resize simulation |
| **Larger backbone** | DINOv3-7B > DINOv3-Large > DINOv3-Base | Scale up as compute allows |
| **Dual expert ensemble** | Reduces correlated errors across image types | Train two experts with different resolutions/augmentations |
| **Semisynthetic specialization** | Hardest class to detect — most miners fail here | Allocate extra data and training time to face-swap and inpainting detection |

The **semisynthetic class** (face swaps, inpainting) is likely where most miners underperform because it requires understanding both the genuine content and the AI modification simultaneously. Allocating proportionally more training data and model capacity to this class will separate you from miners who treat it as an afterthought.
### Anti-Cheating Protections
BitMind has several protections that prevent gaming the system:[2][3]

- **Submission isolation:** A miner cannot pair its own generative model with its own discriminative model to "remember" its own outputs.
- **C2PA verification:** Generative miners must use C2PA-compliant pipelines; validators verify cryptographic provenance metadata.
- **Model entrance exam:** Every submission gets a gatekeeper test before deeper evaluation. Weak models are rejected early.
- **Weekly data refresh:** The benchmark corpus changes weekly, so overfitting to a static test set is impossible.
- **Holdout datasets:** User-contributed and validator-collected holdouts are never exposed in training data.

***
## Part 6: Video Model Architecture
When you are ready to build the video model, the architecture needs temporal awareness. A simple approach that works well:[7][4]

```python
class DINOv3VideoDiscriminator(nn.Module):
    def __init__(self, num_frames=8, num_classes=3):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("facebook/dinov3-large")
        hidden_size = self.backbone.config.hidden_size
        self.num_frames = num_frames

        # Temporal aggregation
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            batch_first=True
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )

    def forward(self, frames):
        # frames: [B, T, C, H, W]
        B, T, C, H, W = frames.shape
        frames_flat = frames.view(B*T, C, H, W)

        # Extract per-frame features
        with torch.no_grad() if not self.training else torch.enable_grad():
            features = self.backbone(pixel_values=frames_flat)
            cls_tokens = features.last_hidden_state[:, 0, :]  # [B*T, D]

        cls_tokens = cls_tokens.view(B, T, -1)  # [B, T, D]

        # Temporal attention
        attended, _ = self.temporal_attn(cls_tokens, cls_tokens, cls_tokens)
        pooled = attended.mean(dim=1)  # [B, D]

        return self.classifier(pooled)
```

Sample 8 frames per video uniformly. Validate that video label definitions match: semisynthetic video uses AI **spatial** modification (not temporal) — face swaps frame-by-frame, not motion synthesis.[1]

***
## Part 7: Key URLs and Resources
| Resource | URL | What it contains |
|---|---|---|
| Main repo | github.com/BitMind-AI/bitmind-subnet | All miner/validator code |
| Mining guide | github.com/.../docs/Mining.md | Step-by-step miner setup |
| GAS benchmark repo | github.com/BitMind-AI/gasbench | Benchmark config and evaluation |
| dfresearch repo | github.com/BitMind-AI/dfresearch | Research baseline models |
| GAS-Station HF | huggingface.co/gasstation | Live adversarial benchmark data |
| Official benchmarks | huggingface.co/datasets/bitmind/bm-image-benchmarks | Entrance exam images |
| Official docs | docs.bitmind.ai | Overview, architecture, roadmap |
| GAS architecture blog | bitmind.ai/blog/gas-subnet-34-generative-adversarial-engine | WTA mechanism details |
| Self-evolving blog | bitmind.ai/blog/how-bitminds-self-evolving-detection-system-works | Full dataset list |
| Developer portal | bitmind.ai/developers | API keys, sandbox, SDK |
| Research page | bitmind.ai/research | Published findings |
| Releases | github.com/.../releases | Latest version notes |

***
## Week-by-Week Summary
| Week | Goal | Key Actions |
|---|---|---|
| **Week 1** | Understand and build data pipeline | Clone repo, read all docs, download GAS-Station + benchmark datasets, build 3-class data loader with distortion augmentation |
| **Week 2** | Train and locally validate image model | Train DINOv3-Large Expert 1, add temperature scaling, run `gascli benchmark`, hit ≥80% entrance exam threshold |
| **Week 3** | Register and go live on mainnet | Testnet → mainnet registration, push image model, monitor W&B leaderboard, identify Brier vs MCC weakness |
| **Week 4+** | Iterate continuously | Train Expert 2 at higher resolution, start video model, refresh weekly with new GAS-Station data, re-push every 1–2 weeks |

Here's your complete BitMind SN34 discriminative miner playbook, built directly from every real source: the main repo, `docs/Mining.md`, the GAS architecture blog, the self-evolving system blog (Jan 2026), official benchmark datasets, `gasbench` releases, and NTIRE 2026 research.

The report covers everything without stopping:

- **The full GAS adversarial loop** — how generative miners feed new adversarial data into your benchmark weekly so your model gets tested against harder fakes every single week. [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/docs/Mining.md)
- **The exact scoring formula** — geometric mean of MCC and Brier score, 60% image / 40% video weighting, and why you need both calibrated probabilities AND correct classification to win. [simplytao](https://simplytao.ai/blog/your-simple-guide-to-bitmind-sn34)
- **WTA decaying threshold** — you need to actually beat the current top miner to earn well; being above average pays almost nothing. [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/docs/Mining.md)
- **Every training dataset** — 15–25M+ images, 100K–500K+ videos, millions of audio clips across real, synthetic, and semisynthetic classes, with all direct Hugging Face links. [bitmind](https://bitmind.ai/blog/gas-subnet-34-generative-adversarial-engine)
- **The full 21-day step-by-step plan** with actual code for the DINOv3-Large classifier, 3-class output, distortion augmentation, temperature calibration, and video temporal architecture. [bitmind](https://bitmind.ai/blog/introducing-bitmind-gas)
- **Entrance exam requirement** — your model must score ≥80% accuracy on `gascli miner benchmark` before mainnet submission even begins. [huggingface](https://huggingface.co/datasets/beshard/bittensor-sn-34/raw/main/sn-34-bitmind.json)
- **No server needed** — push your Safetensors file, validators run it in the cloud, done. [huggingface](https://huggingface.co/datasets/bitmind/bm-image-benchmarks)
- **Competitors and how to beat them** — semisynthetic class is the weakest point for most miners; fresh weekly GAS-Station data is your strongest edge. [bitmind](https://bitmind.ai/blog/how-bitminds-self-evolving-detection-system-works)