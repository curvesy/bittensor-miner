To **win**, you need two things at once: a stronger detector than other miners, and outputs that match BitMind’s exact miner interface, which is a 3-class probability vector for **real**, **synthetic**, and **semisynthetic** media.  BitMind’s own mining guide also says the default example models are not competitive on mainnet, so winning means bringing a custom trained model, not just running the repo as-is. [taostats](https://taostats.io/subnets)

## Best setup

The **absolute best 2026 setup** is a **dual-expert ensemble of two fully fine-tuned DINOv3-7B models**.  In the strongest 2026 result, the team tested several giant backbones, found DINOv3-7B best, and used two different experts: one **high-resolution specialist** at 512×512 with stronger distortion-focused data, and one **robustness specialist** at 288×288 trained across clean plus distorted data. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

At inference, they used **test-time augmentation** and then **weighted ensembling** across both experts.  That is the cleanest answer to “what is the best setup” in 2026. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

## How you actually win

You do **not** win just by having a big backbone; you win by training for the exact failure modes validators care about, which in 2026 means robustness to crops, resize, compression, blur, noise, and mixed distortions.  The NTIRE 2026 top methods used large and diverse training data, multi-level distortion pipelines, end-to-end fine-tuning, and complementary experts instead of one single detector. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

For BitMind specifically, you must also return the full multiclass probability vector instead of a binary score, because the docs say binary-style outputs only get partial credit.  So the winning formula is: **best backbone + distortion robustness + calibrated multiclass output**. [taostats](https://taostats.io/subnets)

## Best path for you

If you mean the **absolute best**, use:
- **DINOv3-7B expert 1**, full fine-tune, 512×512, high-resolution specialist. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)
- **DINOv3-7B expert 2**, full fine-tune, 288×288, robustness specialist. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)
- **TTA + weighted ensemble** at inference. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

If you mean the **best path you can realistically build toward**, train the detector on a strong GPU, then deploy the miner endpoint separately, because BitMind’s docs say training likely needs at least a consumer-grade GPU while many mining deployments can run in CPU-only environments.  So the practical roadmap is: **train big, deploy lean, and always return the 3-class probabilities exactly the way the subnet expects**. [taostats](https://taostats.io/subnets)

The one-sentence version is: **the best 2026 setup is a dual DINOv3-7B full-fine-tune ensemble trained for heavy real-world distortions and served as a calibrated 3-class BitMind miner**. [taostats](https://taostats.io/subnets)

To **win**, you need two things at once: a stronger detector than other miners, and outputs that match BitMind’s exact miner interface, which is a 3-class probability vector for **real**, **synthetic**, and **semisynthetic** media.  BitMind’s own mining guide also says the default example models are not competitive on mainnet, so winning means bringing a custom trained model, not just running the repo as-is. [taostats](https://taostats.io/subnets)

## Best setup

The **absolute best 2026 setup** is a **dual-expert ensemble of two fully fine-tuned DINOv3-7B models**.  In the strongest 2026 result, the team tested several giant backbones, found DINOv3-7B best, and used two different experts: one **high-resolution specialist** at 512×512 with stronger distortion-focused data, and one **robustness specialist** at 288×288 trained across clean plus distorted data. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

At inference, they used **test-time augmentation** and then **weighted ensembling** across both experts.  That is the cleanest answer to “what is the best setup” in 2026. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

## How you actually win

You do **not** win just by having a big backbone; you win by training for the exact failure modes validators care about, which in 2026 means robustness to crops, resize, compression, blur, noise, and mixed distortions.  The NTIRE 2026 top methods used large and diverse training data, multi-level distortion pipelines, end-to-end fine-tuning, and complementary experts instead of one single detector. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

For BitMind specifically, you must also return the full multiclass probability vector instead of a binary score, because the docs say binary-style outputs only get partial credit.  So the winning formula is: **best backbone + distortion robustness + calibrated multiclass output**. [taostats](https://taostats.io/subnets)

## Best path for you

If you mean the **absolute best**, use:
- **DINOv3-7B expert 1**, full fine-tune, 512×512, high-resolution specialist. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)
- **DINOv3-7B expert 2**, full fine-tune, 288×288, robustness specialist. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)
- **TTA + weighted ensemble** at inference. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

If you mean the **best path you can realistically build toward**, train the detector on a strong GPU, then deploy the miner endpoint separately, because BitMind’s docs say training likely needs at least a consumer-grade GPU while many mining deployments can run in CPU-only environments.  So the practical roadmap is: **train big, deploy lean, and always return the 3-class probabilities exactly the way the subnet expects**. [taostats](https://taostats.io/subnets)

The one-sentence version is: **the best 2026 setup is a dual DINOv3-7B full-fine-tune ensemble trained for heavy real-world distortions and served as a calibrated 3-class BitMind miner**. [taostats](https://taostats.io/subnets)

Good — now I have everything I need directly from the real repo. Here is the full honest answer:

## What you can mine right now: 3 modalities

Yes — **you can push all three**. The current SN34 README explicitly says miners can submit **one model per modality per hotkey**: image, video, and audio.  Each is scored independently using `sn34_score`.  You do **not** have to pick one — a strong miner submits all three. [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/README.md)

**Important format update:** ONNX is **deprecated**. The repo now says **Safetensors only**.  Make sure you convert/export your models in `.safetensors`, not `.onnx`. [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/README.md)

***

## The exact miner flow (from real repo)

This is the actual flow from docs and README — not guesswork: [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/docs/Mining.md)

**Step 1 — Environment setup**
```bash
git clone https://github.com/BitMind-AI/bitmind-subnet.git
cd bitmind-subnet
./install.sh
conda create -y -n bitmind python=3.10
conda activate bitmind
cp .env.miner.template .env.miner   # fill in wallet + axon info
```

**Step 2 — Train your models** (you do this offline, on your own GPU)

You train **three separate models** — one per modality. Each must output a **3-class probability vector: [p_real, p_synthetic, p_semisynthetic]**.  Semisynthetic means AI-modified (faceswap, inpainting) but not fully generated. Returning only binary output gives you **partial credit only**. [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/docs/Mining.md)

**Step 3 — Test locally before registering**

The repo has a local benchmark command so you can evaluate your model before spending TAO to register: [github](https://github.com/BitMind-AI/bitmind-subnet/releases)
```bash
gascli miner benchmark --image-model /path/image.safetensors
gascli miner benchmark --video-model /path/video.safetensors
```
This runs the exact same entrance exam the validators use. Do this first. [github](https://github.com/BitMind-AI/bitmind-subnet/releases)

**Step 4 — Register on testnet first**
```bash
btcli s register --netuid 168 --wallet.name [name] --wallet.hotkey [hotkey] --subtensor.network test
```
Test on testnet (netuid 168) before burning TAO on mainnet. [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/docs/Mining.md)

**Step 5 — Register on mainnet**
```bash
btcli s register --netuid 34 --wallet.name [name] --wallet.hotkey [hotkey] --subtensor.network finney
```

**Step 6 — Push your models** via `gascli`: [github](https://github.com/BitMind-AI/bitmind-subnet)
```bash
gascli discriminator push \
  --image-model /path/image.safetensors \
  --video-model /path/video.safetensors \
  --audio-model /path/audio.safetensors \
  --wallet-name default --hotkey-name default
```
Or if not using gascli: [github](https://github.com/BitMind-AI/bitmind-subnet)
```bash
python neurons/discriminator/push_model.py \
  --safetensors-dir /path/to/models \
  --wallet-name default --hotkey-name default
```

**Step 7 — No server needed**

You do **not** run a live axon server for discriminative mining.  Validators cloud-evaluate your models on their own infrastructure. Your job after pushing is just to keep improving and re-pushing better models. [bitmind](https://bitmind.ai/blog/introducing-bitmind-gas)

***

## 2–3 week action plan

| Week | What to do |
|---|---|
| **Week 1** | Clone repo, set up conda env, understand the `3-class output format`. Start collecting training data: use GAS-Station (600K+ generated images, 200K+ videos on HuggingFace) + real datasets.  [simplytao](https://simplytao.ai/blog/your-simple-guide-to-bitmind-sn34) Start training DINOv3-Large image model full fine-tune on 3-class labels. |
| **Week 2** | Train and evaluate locally with `gascli benchmark`. Tune for both MCC and Brier score — because `sn34_score` is their **geometric mean**, you need both high accuracy AND calibrated probabilities.  [simplytao](https://simplytao.ai/blog/your-simple-guide-to-bitmind-sn34) Register on **testnet** (netuid 168), push, observe real validator scores on W&B leaderboard.  [github](https://github.com/BitMind-AI/bitmind-subnet) |
| **Week 3** | Fix weak spots from testnet results. Start a second image expert (different resolution/augmentation) for ensemble. Begin training video model. Register on **mainnet** (netuid 34) with your best image model first. Push video and audio models when ready.  [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/README.md) |

***

## What the validator actually does to score you

Validators send you image or video **challenges** randomly drawn from their cache (real, synthetic, semisynthetic), augmented with random distortions to prevent lookup gaming.  Your model runs **cloud-side** (not on your hardware), and you're scored on `sn34_score = geometric_mean(MCC, Brier)`.  Datasets refresh **weekly** with fresh GAS-Station data so a model that was good last week can drift — you must keep improving and re-pushing. [simplytao](https://simplytao.ai/blog/your-simple-guide-to-bitmind-sn34)

***

## Short answer

- **Can you do all 3 modalities?** Yes — image, video, audio, each one separate model, each scored independently. [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/README.md)
- **Format:** Safetensors only. ONNX is deprecated. [github](https://github.com/BitMind-AI/bitmind-subnet/blob/main/README.md)
- **No live server needed.** Push once, validators run it in the cloud. [bitmind](https://bitmind.ai/blog/introducing-bitmind-gas)
- **Score what matters:** 3-class probability vector, geometric mean of MCC + Brier. Binary output = partial credit only. [simplytao](https://simplytao.ai/blog/your-simple-guide-to-bitmind-sn34)
- **Test first:** use `gascli miner benchmark` locally before spending TAO registering. [github](https://github.com/BitMind-AI/bitmind-subnet/releases)

No — it does **not** look like a dead old repo. The README still describes the core job correctly: miners submit multiclass predictions for **real / synthetic / semisynthetic** media, and validators challenge them with cached and augmented image or video samples. [taostats](https://taostats.io/subnets)

But the releases show the subnet has **evolved beyond the older simple description**. The project moved to **GAS / Generative Adversarial Subnet** in v4.0.0, added an automatic **model entrance exam** plus local benchmarking in v4.0.4, and later added new dataset formats and more datasets in v4.0.9.  So the old high-level idea is still true, but the **actual competitive miner workflow is newer and more structured** than the bare README summary suggests. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

Yes, other miners are almost certainly using this **newer flow**, not just the old “run a classifier and wait” style, because the release notes say **every new model submission** now gets an automatic entrance exam before deeper evaluation.  That means the practical game is: train a model, submit it, pass the gatekeeper benchmark, then compete on the current validator datasets and augmentations. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

The biggest clue that the subnet is doing more now is in the validator-side data pipeline. The README says validators continuously refresh their local media cache using Hugging Face datasets and locally generated synthetic media, then apply random augmentations before scoring miners.  The newer releases extend that with variable-resolution challenges, metadata-aware logging, benchmark datasets, and support for more download formats, which means the validator environment is actively changing rather than frozen. [taostats](https://taostats.io/subnets)

So the right way to think about it is:

- **README = core concept** of the subnet. [taostats](https://taostats.io/subnets)
- **Releases = current real rules of competition**. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

If there is ever a mismatch, trust the newer release notes and the latest CLI workflow over older prose docs. [docs.learnbittensor](https://docs.learnbittensor.org/subnets/understanding-subnets)

My honest answer: **the repo is active, not stale, but some docs are higher-level and lag behind the current miner flow.**  For competing seriously, you should study the **latest releases first**, then the mining guide, then the actual CLI and model-submission path. [taostats](https://taostats.io/subnets)