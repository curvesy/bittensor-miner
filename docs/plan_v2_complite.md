# BitMind SN34 Discriminator Plan V2 Complete

## 000. Purpose
This document is the operating plan for building a serious SN34 BitMind/GAS discriminative miner.
It consolidates local notes, the cloned `bitmind-subnet` repo, the cloned `gasbench` repo, and BitMind GAS architecture material.
The plan is written for a 2026-style system: reproducible, benchmark-driven, data-refresh aware, and competition-focused.
The first target is a competitive image discriminator.
The second target is video.
The third target is audio.
The first submitted model should not be a toy baseline.
The first submitted model should pass the entrance exam locally before upload.
The miner should optimize for SN34 score, not only raw accuracy.
The miner should be treated as an ML product pipeline, not a one-time model upload.

## 001. Current Source Of Truth
Use `/home/sina/projects/BitMind_discriminator/bitmind-subnet` for SN34 CLI and submission behavior.
Use `/home/sina/projects/BitMind_discriminator/gasbench` for local benchmark behavior.
Use `/home/sina/projects/BitMind_discriminator/docs` for prior research notes and strategy.
Use `gasbench/src/gasbench/dataset/configs/*.yaml` for public dataset inventory.
Use `gasbench/docs/Safetensors.md` for model packaging requirements.
Use `bitmind-subnet/docs/Discriminative-Mining.md` for push and evaluation pipeline.
Use `bitmind-subnet/docs/Incentive.md` for reward logic.
Use the official BitMind blog for GAS architecture assumptions.
When local notes conflict with current repo code, trust current repo code.
When README conflicts with a more specific current spec, trust the more specific spec and verify in code.
When old ONNX docs conflict with Safetensors docs, trust Safetensors docs.

## 002. Critical Correction From Earlier Notes
The current GASBench standard model output is binary.
Class `0` means real.
Class `1` means synthetic.
Semisynthetic samples are tracked in metadata.
Semisynthetic samples are mapped to synthetic for scoring.
The current standard config uses `num_classes: 2`.
The current expected output shape is `[batch_size, 2]`.
The model returns logits, not probabilities.
GASBench applies softmax internally.
Older notes saying mandatory `[real, synthetic, semisynthetic]` output are stale for the current Safetensors path.
Three-class outputs are still tolerated by inference utility code.
However, three-class output is not the current standard path.
For our project, use binary output.
Train on semisynthetic data.
Label semisynthetic as synthetic.
Track semisynthetic accuracy separately in our own evaluation.

## 003. Competition Reality
SN34 GAS is no longer a live endpoint discriminator race.
Discriminator miners submit model artifacts.
Validators or BitMind evaluation workers run submitted models in cloud infrastructure.
You do not need to host a GPU server for discriminator inference.
You do need to train strong models offline.
Submitted models are benchmarked in rounds.
Each modality is evaluated separately.
Image, video, and audio are separate competition surfaces.
The benchmark includes public data.
The benchmark includes GAS-Station data.
The benchmark includes private holdouts.
Private holdouts are the reason overfitting public datasets is dangerous.
The scoring target is `sn34_score`.
The reward mechanism is harsh.
Winner-take-all behavior means average models are not economically interesting.
The system rewards continuous improvement.
The benchmark evolves.
Your model must evolve with it.

## 004. Strategic Decision
Start with image.
Do not begin by trying to submit image, video, and audio together.
Image has the cleanest path for one serious builder.
Image has the strongest current 2026 architecture evidence.
Image iteration is faster than video and audio.
Image gives the fastest feedback loop through GASBench.
Video should begin after image is benchmark-stable.
Audio should begin after image and video unless you have a separate audio edge.
The project should be image-first but not image-only.
The codebase should be designed so video and audio can be added later.

## 005. Target Architecture Summary
The recommended image architecture is a two-DINOv3 expert ensemble.
Expert A should specialize in broad real-vs-synthetic discrimination.
Expert B should specialize in high-resolution artifacts and robustness.
Both experts should produce binary logits.
Fusion should happen in logit space.
The final output should be `[B, 2]` logits.
A temperature parameter should calibrate final logits.
Calibration is mandatory because Brier score matters.
The submitted package should look like one model to GASBench.
The internal model can contain multiple experts if it fits sandbox and runtime constraints.
The first serious version can be one DINOv3 expert.
The second serious version should add the second DINOv3 expert.
The third version may add a heterogeneous branch.

## 006. Why Two DINOv3 Experts
DINOv3 is strong for dense visual representation.
Fake-image detection often depends on local texture and high-frequency inconsistencies.
Two experts reduce correlated errors.
A low-resolution broad expert catches global distribution cues.
A high-resolution robust expert catches local artifacts.
Different augmentation policies create different failure patterns.
Different input resolutions create different failure patterns.
Logit fusion uses the full confidence range.
Temperature scaling improves calibration.
This is more competitive than a single shallow classifier.
This is more task-aligned than a general VLM-only approach.

## 007. What Not To Do
Do not submit ONNX.
Do not output only a single sigmoid score unless you deliberately handle shape expectations.
Do not train only on GAS-Station.
Do not train only on public benchmark data.
Do not ignore semisynthetic data.
Do not chase clean validation accuracy while Brier score gets worse.
Do not push every checkpoint.
Do not push before `gasbench --small` passes.
Do not start with Qwen, Molmo, or another general VLM as the submitted detector.
Do not use network calls in `model.py`.
Do not use blocked imports in `model.py`.
Do not rely on external files not included in the ZIP package.
Do not assume old testnet netuid values are current.
Do not assume older docs about three classes are current.
Do not assume one public benchmark run predicts private holdout performance.

## 008. Repository Layout
Workspace root is `/home/sina/projects/BitMind_discriminator`.
Local notes are in `/home/sina/projects/BitMind_discriminator/docs`.
BitMind subnet repo is `/home/sina/projects/BitMind_discriminator/bitmind-subnet`.
GASBench repo is `/home/sina/projects/BitMind_discriminator/gasbench`.
New project code should be placed in a dedicated directory such as `/home/sina/projects/BitMind_discriminator/sn34_discriminator`.
Model packages should be placed under `artifacts/packages`.
Training checkpoints should be placed under `artifacts/checkpoints`.
Benchmark outputs should be placed under `artifacts/benchmarks`.
Dataset caches should be placed on large storage, not inside the repo.
The default GASBench cache path may be `/tmp` or `/.cache/gasbench`.
Override cache location explicitly.

## 009. Proposed Project Structure
Create `sn34_discriminator/`.
Create `sn34_discriminator/configs/`.
Create `sn34_discriminator/configs/data/`.
Create `sn34_discriminator/configs/train/`.
Create `sn34_discriminator/configs/model/`.
Create `sn34_discriminator/src/`.
Create `sn34_discriminator/src/data/`.
Create `sn34_discriminator/src/models/`.
Create `sn34_discriminator/src/training/`.
Create `sn34_discriminator/src/evaluation/`.
Create `sn34_discriminator/src/calibration/`.
Create `sn34_discriminator/src/packaging/`.
Create `sn34_discriminator/scripts/`.
Create `sn34_discriminator/artifacts/`.
Create `sn34_discriminator/artifacts/checkpoints/`.
Create `sn34_discriminator/artifacts/packages/`.
Create `sn34_discriminator/artifacts/benchmarks/`.
Create `sn34_discriminator/artifacts/reports/`.
Create `sn34_discriminator/notebooks/` only for exploration.
Keep production training outside notebooks.

## 010. Environment Plan
Use Python 3.10 or newer.
Use the BitMind repo install script for GAS CLI.
Use GASBench editable install for local benchmark.
Use a separate training environment if DINOv3 dependencies require it.
Do not let training dependencies pollute the submission package.
The submission package only needs allowed imports.
The training environment can use more tools.
The model package environment is constrained by GASBench sandbox rules.
Use CUDA-capable GPUs for training.
Use bf16 where supported.
Use gradient checkpointing if full fine-tuning DINOv3-Large.
Use distributed training only after single-GPU pipeline is correct.

## 011. Setup Commands
Run `cd /home/sina/projects/BitMind_discriminator/bitmind-subnet`.
Run `./install.sh --no-system-deps` for discriminator-only setup.
Run `source .venv/bin/activate`.
Run `gascli --help`.
Run `gascli d --help`.
Run `gascli d push --help`.
Run `gascli d perf --help`.
Run `cd /home/sina/projects/BitMind_discriminator/gasbench`.
Run `pip install -e .`.
Run `gasbench --help`.
Run `gasbench run --help`.
If `pip` is unavailable, use the active BitMind virtual environment.
If dependency installation needs network, approve it explicitly.

## 012. Model Package Contract
Package directory must contain `model_config.yaml`.
Package directory must contain `model.py`.
Package directory must contain at least one `.safetensors` weights file.
`model.py` must define `load_model(weights_path, num_classes)`.
`load_model` must return a `torch.nn.Module`.
The returned model must run in eval mode.
The model must accept image input as `uint8`.
The model must normalize inside `forward`.
The model must output raw logits.
The model must output shape `[B, 2]`.
The ZIP must include all required local code.
The ZIP must not require network downloads.
The ZIP must not use blocked imports.
The ZIP must be benchmarked locally before upload.

## 013. Submission Config Example
Use `name: "sn34-dinov3-image-v1"`.
Use `version: "1.0.0"`.
Use `modality: "image"`.
Use `dtype: "bfloat16"` if supported.
Use `preprocessing.resize: [288, 288]` for first DINOv3-Large model.
Use `model.num_classes: 2`.
Use `model.weights_file: "model.safetensors"`.
Use fixed resize values that your model expects.
Do not assume GASBench applies ImageNet normalization.
Do normalization inside `forward`.

## 014. Image Input Contract
Input shape is `[B, 3, H, W]`.
Input dtype is `uint8`.
Input range is `[0, 255]`.
Input color format is RGB.
Convert to floating point inside model.
Divide by `255.0` inside model.
Apply mean and standard deviation inside model.
Use the same normalization used during training.
Return logits.
Do not return softmax probabilities.

## 015. Video Input Contract
Input shape is `[B, T, 3, H, W]`.
Input dtype is `uint8`.
Input range is `[0, 255]`.
Input color format is RGB.
`num_frames` is controlled by `model_config.yaml`.
Maximum video frame count is constrained by GASBench.
The video model must aggregate temporal information internally.
Frame-only averaging is an acceptable first baseline.
A temporal transformer or TSM-style module is better for v2.
Video should not begin until image is stable.

## 016. Audio Input Contract
Input shape is `[B, 96000]` for 6 seconds at 16 kHz.
Input dtype is `float32`.
Input range is `[-1, 1]`.
Input is mono.
Audio model should output `[B, 2]` logits.
Audio should use spectrogram or wav encoder internally.
Audio is phase three.

## 017. Label Contract
Use `0` for real.
Use `1` for synthetic.
Use `1` for semisynthetic.
Keep a separate metadata field for original media type.
During training, track semisynthetic examples separately.
During scoring, binary labels are used.
During error analysis, split errors by original media type.
Do not train a final three-class head for the current main package.
If training a three-class auxiliary model, distill it into binary final logits.

## 018. Scoring Contract
SN34 score uses MCC and Brier.
MCC measures discrimination.
Brier measures calibration.
MCC alone is insufficient.
Accuracy alone is insufficient.
Brier has high practical importance.
Overconfident wrong predictions are expensive.
Temperature scaling is mandatory.
Validation must report MCC.
Validation must report Brier.
Validation must report SN34 score.
Validation must report per-dataset accuracy.
Validation must report real false-positive rate.
Validation must report synthetic false-negative rate.
Validation must report semisynthetic false-negative rate.

## 019. Entrance Exam Gate
Run `gasbench run --image-model ./model_dir --debug`.
Fix package bugs found by debug mode.
Run `gasbench run --image-model ./model_dir --small`.
Treat `--small` as the local entrance exam approximation.
Do not push if `--small` fails.
Do not push if accuracy is barely above threshold but Brier is poor.
Do not push if inference is too slow.
Do not push if model load time is unstable.
After `--small`, run `--full`.
After `--full`, run `--gasstation-only`.
Keep all result JSON files.
Compare result JSON files across model versions.

## 020. Data Inventory Summary
GASBench image config currently contains 104 datasets.
GASBench video config currently contains 125 datasets.
GASBench audio config currently contains 106 datasets.
Image benchmark size is 55000.
Video benchmark size is 26000.
Audio benchmark size is 37000.
Image public config has 59 real datasets.
Image public config has 43 synthetic datasets.
Image public config has 2 semisynthetic datasets.
Video public config has 61 real datasets.
Video public config has 51 synthetic datasets.
Video public config has 13 semisynthetic datasets.
Audio public config has 54 real datasets.
Audio public config has 52 synthetic datasets.
The source of truth is the YAML configs, not this summary.

## 021. Where To Get Data
Most listed datasets are Hugging Face datasets.
Use the `path` field in GASBench YAML as the Hugging Face dataset repo ID.
Example: `gasstation/gs-images-v3`.
Example: `bitmind/Dalle-3-1M`.
Example: `drawthingsai/megalith-10m`.
Example: `gasstation/gs-videos-v3`.
GASBench can download and cache benchmark data.
For training, use Hugging Face `datasets`, `huggingface_hub`, or GASBench download utilities.
Use `HF_TOKEN` for gated datasets if required.
Store datasets on large disk.
Never store large datasets in git.
Record exact dataset revisions when possible.
Record exact GAS-Station ISO week when possible.

## 022. Data Storage Plan
Use a large mounted disk for raw data.
Recommended root: `/data/sn34`.
Recommended raw image path: `/data/sn34/raw/image`.
Recommended raw video path: `/data/sn34/raw/video`.
Recommended raw audio path: `/data/sn34/raw/audio`.
Recommended processed image path: `/data/sn34/processed/image`.
Recommended processed video path: `/data/sn34/processed/video`.
Recommended metadata path: `/data/sn34/metadata`.
Recommended GASBench cache path: `/data/sn34/gasbench_cache`.
Recommended HF cache path: `/data/sn34/hf_cache`.
Set `HF_HOME=/data/sn34/hf_cache`.
Set `HF_DATASETS_CACHE=/data/sn34/hf_cache/datasets`.
Set `HUGGINGFACE_HUB_CACHE=/data/sn34/hf_cache/hub`.
Set `GASBENCH_CACHE=/data/sn34/gasbench_cache` if wiring your own scripts.

## 023. Image Data Priority Tier 0
Use `gasstation/gs-images-v3`.
This is the most important freshness source.
Use it every weekly refresh cycle.
Track generator metadata when available.
Track sample date or ISO week when available.
Treat recent GAS-Station data as high value.
Do not overfit only GAS-Station.
Mix GAS-Station with broad real and synthetic data.
Use GAS-Station for hard-negative fine-tuning.
Use GAS-Station for final validation slices.

## 024. Image Data Priority Tier 1 Real
Use `nlphuji/flickr30k`.
Use `drawthingsai/megalith-10m`.
Use `bitmind/bm-eidon-image`.
Use `bitmind/celeb-a-hq`.
Use `bitmind/ffhq-256`.
Use `bitmind/MS-COCO-unique-256`.
Use `bitmind/open-image-v7-256`.
Use `detection-datasets/fashionpedia`.
Use `bitmind/AFHQ`.
Use `bitmind/lfw`.
Use real document and OCR datasets for texture variety.
Use real animal and plant datasets for non-face variety.
Use real medical and food datasets for domain variety.
Use real scene datasets for generalization.

## 025. Image Data Priority Tier 1 Synthetic
Use `gasstation/gs-images-v3`.
Use `bitmind/Dalle-3-1M`.
Use `bitmind/JourneyDB`.
Use `bitmind/GenImage_MidJourney`.
Use `bitmind/klingai-images`.
Use `bitmind/ideogram-27k`.
Use `bitmind/SyntheticFacesHQ`.
Use `bitmind/Deepfake-leonardo-stablecog`.
Use `bitmind/bm-aura-imagegen`.
Use `bitmind/bm-imagine`.
Use `jackyhate/text-to-image-2M`.
Use `Andrew613/PICA-100K`.
Use `bitmind/Nano-banana-150k`.
Use `Rapidata/bananamark-dataset`.
Use `ComplexDataLab/OpenFake` fake split.
Use `34data` synthetic sets after core data works.

## 026. Image Data Priority Tier 1 Semisynthetic
Use `bitmind/face-swap`.
Use `34data/receipts-i2i`.
Use semisynthetic examples as synthetic label.
Track semisynthetic as a separate validation bucket.
Oversample semisynthetic if model misses it.
Add inpainting-style data when available.
Add face-swap data when available.
Add document-editing data when available.
Add image-to-image manipulated data when available.

## 027. Image Data Priority Tier 2 Broad Real
Use `bitmind/caltech-256`.
Use `bitmind/caltech-101`.
Use `bitmind/dtd`.
Use `bitmind/idoc-mugshots-images`.
Use `allenai/CoSyn-400K`.
Use `CausalLM/Retrievatar`.
Use `YongchengYAO/MedVision`.
Use `ethz/food101`.
Use `MMMU/MMMU`.
Use `FreedomIntelligence/PubMedVision`.
Use `MMMGBench/MMMG`.
Use `huggan/wikiart`.
Use `OpenDriveLab/OpenScene`.
Use `HuggingFaceM4/FairFace`.
Use `EduardoPacheco/FoodSeg103`.

## 028. Image Data Priority Tier 2 34data
Use `34data/47-plant-species`.
Use `34data/animal-10`.
Use `34data/birds-525-species`.
Use `34data/cub-200-2011`.
Use `dpdl-benchmark/oxford_flowers102`.
Use `34data/animal-90`.
Use `34data/fruits-vegetables`.
Use `34data/sea-animals-image`.
Use `34data/60k-car`.
Use `34data/large-receipt-image-dataset-SRD`.
Use `34data/FaceDisguiseDatabase-image`.
Use `34data/SoloFace`.
Use `34data/Mandrillus-Face`.
Use `34data/FDDB_Dataset`.
Use `34data/nepali-food-images`.
Use these for breadth after core model is working.

## 029. Image Data Priority Tier 2 34data Synthetic
Use `34data/nano-receipts`.
Use `34data/digi2real`.
Use `34data/fake-animals-images`.
Use `34data/Synthetic-Images-Fire-Scenario`.
Use `34data/synthetic-dataset`.
Use `34data/Midjourneyv5-5K`.
Use `34data/fake_sdxl_12k-part-1`.
Use `34data/fake_sdxl_12k-part-2`.
Use `34data/fake_sdxl_12k-part-3`.
Use `34data/fake_sdxl_12k-part-4`.
Use `34data/Synthetic-Dog-Images`.
Use `34data/stable-imagenet1k-flat`.
Use these for generator diversity.

## 030. Video Data Priority Tier 0
Use `gasstation/gs-videos-v3`.
Use it only after image is stable.
Track recent video slices.
Track generator metadata when available.
Use video for phase two training.
Do not attempt high-end video before image package passes.

## 031. Video Data Priority Tier 1 Real
Use `bitmind/bm-eidon-video`.
Use `facebook/PE-Video`.
Use `shangxd/imagenet-vidvrd`.
Use `Pai3dot14/Moments_in_Time_Raw_50k`.
Use `bitmind/UCF101Fullvideo`.
Use `Hemgg/Physics-101-Video-dataset`.
Use `SushantGautam/SoccerNet-10s-5Class`.
Use `builddotai/Egocentric-100K`.
Use `TencentARC/VPData`.
Use `34data` real video sets for breadth.

## 032. Video Data Priority Tier 1 Synthetic
Use `gasstation/gs-videos-v3`.
Use `Rapidata/text-2-video-human-preferences-veo3`.
Use `Rapidata/text-2-video-human-preferences-veo2`.
Use `bitmind/aura-video`.
Use `bitmind/aislop-videos`.
Use `hi-paris/FakeParts` T2V.
Use `faridlab/deepaction_v1` synthetic splits.
Use `saiyan-world/Goku-MovieGenBench`.
Use `bitmind/klingai-videos`.
Use `bitmind/VidProM`.
Use `kevinzzz8866/ByteDance_Synthetic_Videos`.
Use `WenhaoWang/VideoUFO`.
Use `chungimungi/VideoDPO-10k`.
Use `Rapidata/text-2-video-human-preferences-wan2.1`.

## 033. Video Data Priority Tier 1 Semisynthetic
Use `bitmind/semisynthetic-video`.
Use `hi-paris/FakeParts` faceswap.
Use `hi-paris/FakeParts` inpainting.
Use `hi-paris/FakeParts` outpainting.
Use `hi-paris/FakeParts` stylechange.
Use `Hemgg/deep-fake-detection-dfd-entire-original-datasett` fake split.
Use `kontur-ai/rtfs-10k` inswapper.
Use `kontur-ai/rtfs-10k` uniface.
Use `34data/fmfcc-v-fake`.
Use `34data/polyglotfake-fake`.
Use `34data/blendface`.
Use `34data/dagan`.
Use `34data/wav2lip`.

## 034. Audio Data Priority Tier 0
Audio is phase three.
Do not block image launch for audio.
Use GASBench audio config when ready.
Audio has 106 public config entries.
Audio target input is 6 seconds at 16 kHz.
Audio output is binary logits.
Audio needs a different modeling stack.
Use ASVspoof-style anti-spoofing architecture as baseline.
Use wav2vec2 or spectrogram CNN as first serious baseline.

## 035. Audio Data Priority Tier 1 Real
Use `fixie-ai/common_voice_17_0`.
Use `facebook/voxpopuli`.
Use `edinburghcstr/ami`.
Use `facebook/omnilingual-asr-corpus`.
Use `speechcolab/gigaspeech`.
Use `MLCommons/peoples_speech`.
Use `parler-tts/mls_eng_10k`.
Use `ylacombe/english_dialects`.
Use `myleslinder/crema-d`.
Use `openslr/librispeech_asr`.
Use `34data` real audio sets for breadth.

## 036. Audio Data Priority Tier 1 Synthetic
Use `DeepFake-Audio-Rangers/Arabic_Audio_Deepfake`.
Use `CSALT/deepfake_detection_dataset_urdu` spoofed splits.
Use `yhaha/EmoVoice-DB`.
Use `tutu0604/UltraVoice`.
Use `unfake/fake_voices`.
Use `skypro1111/elevenlabs_dataset`.
Use `velocity-engg/eleven_labs_dataset`.
Use `Sh1man/elevenlabs`.
Use `NeoBoy/elevenlabsSpeechTest`.
Use `ash56/ShiftySpeech`.
Use `shb777/gemini-flash-2.0-speech`.
Use `laion/reference_ai_voices_with_timbre_annotations`.
Use `34data/asvspoof2021-df-eval`.
Use `34data/asvspoof2021-la-eval`.
Use `34data/asvspoof2021-pa-eval`.
Use `34data` v14 fake TTS sets.

## 037. Human Vertical
The BitMind CLI exposes `--vertical general`.
The BitMind CLI exposes `--vertical human`.
The human vertical supports image and video.
The human vertical does not support audio.
Do not use `--vertical human` with audio.
Start with `general`.
Evaluate whether `human` is economically useful after first successful general image model.
For human vertical, emphasize faces, people, body, and video person manipulation data.
Use `image_human_datasets.yaml` when training a human-focused image model.
Use `video_human_datasets.yaml` when training a human-focused video model.

## 038. Training Data Mix V1
Use 40 percent real.
Use 40 percent synthetic.
Use 20 percent semisynthetic labeled synthetic.
Cap per-dataset samples to avoid dominance.
Never let one large dataset dominate a batch.
Stratify batches by media type.
Stratify synthetic batches by generator family when possible.
Stratify real batches by domain.
Keep a separate validation split.
Never train on your final validation split.
Refresh training data weekly.

## 039. Training Data Mix V2
Use 35 percent real.
Use 45 percent synthetic.
Use 20 percent semisynthetic.
Increase synthetic weight if false negatives are high.
Increase real weight if false positives are high.
Increase semisynthetic weight if manipulation misses are high.
Increase recent GAS-Station weight if GAS-only score is low.
Use curriculum learning for distortions.
Start with mild augmentations.
End with mixed heavy augmentations.

## 040. Validation Splits
Create `val_static`.
Create `val_gas_recent`.
Create `val_semisynthetic`.
Create `val_distorted`.
Create `val_faces`.
Create `val_documents`.
Create `val_nature`.
Create `val_low_quality`.
Create `val_high_res`.
Use no overlap between train and validation.
Deduplicate images by perceptual hash.
Deduplicate near-duplicates when possible.
Record dataset source for every validation sample.

## 041. Augmentation Plan
Use JPEG compression.
Use WebP compression if training code supports it.
Use random resize crop.
Use center crop sometimes.
Use downscale-upscale.
Use Gaussian blur.
Use motion blur lightly.
Use Gaussian noise.
Use color jitter.
Use hue and saturation shifts lightly.
Use random grayscale lightly.
Use sharpen lightly.
Use gamma changes.
Use mild perspective changes.
Use crop probability similar to GASBench.
Avoid augmentations that destroy forensic signal too aggressively early.
Use hard augmentation only in later epochs.

## 042. Distortion Curriculum
Level 0 means clean.
Level 1 means one mild distortion.
Level 2 means two mild distortions.
Level 3 means mixed moderate distortions.
Level 4 means heavy but realistic distortions.
Sample all levels during final training.
Train Expert A with balanced distortion.
Train Expert B with heavier distortion.
Expert B should be robust to degraded media.
Expert B should not become blind to clean high-quality fakes.

## 043. Model V0
Build V0 only to prove packaging.
Use a tiny CNN.
Use `num_classes: 2`.
Run `gasbench --debug`.
Do not push V0.
Delete V0 package after package mechanics are understood.
Keep V0 code as a package template.

## 044. Model V1
Build V1 as one DINOv3-Large or practical equivalent.
Use binary head.
Train at 224, 256, or 288 resolution.
Use robust augmentation.
Use BCE-style or cross-entropy objective.
Report MCC, Brier, SN34 score.
Run GASBench debug.
Run GASBench small.
Run GASBench full.
Push only if strong.

## 045. Model V2
Build V2 as two DINOv3 experts.
Expert A uses normal resolution.
Expert B uses higher resolution if compute allows.
Expert A uses broad data.
Expert B uses hard data.
Expert A uses moderate augmentations.
Expert B uses harder augmentations.
Fuse logits.
Calibrate fused logits.
Benchmark V2 against V1.
Push only if V2 beats V1 on local metrics and calibration.

## 046. Model V3
Add a heterogeneous branch only after V2 is stable.
Candidate branch is CLIP ViT-L/14.
Candidate branch is MetaCLIP-like if available.
Candidate branch is C-RADIO only if package constraints are manageable.
Do not add a branch that increases runtime too much.
Do not add a branch that worsens Brier.
Use learned or fixed logit weights.
Keep model package understandable.

## 047. DINOv3 Expert A
Purpose is broad discrimination.
Resolution should be affordable.
Data mix should be broad.
Augmentation should be moderate.
Training should emphasize generalization.
Loss should handle hard negatives.
Validation should watch false positives.
Expert A should be stable.
Expert A should avoid overconfidence.

## 048. DINOv3 Expert B
Purpose is robustness.
Resolution can be higher.
Data mix should emphasize semisynthetic and GAS-Station.
Augmentation should be stronger.
Training should emphasize manipulated media.
Validation should watch semisynthetic misses.
Expert B should catch local artifacts.
Expert B should not overfit to compression artifacts.

## 049. Fusion
Collect logits from Expert A.
Collect logits from Expert B.
Use weighted average in logit space.
Start with weights `0.5` and `0.5`.
Tune weights on validation.
Do not tune weights on GASBench final test results only.
Avoid probability averaging.
Apply temperature scaling after fusion.
Keep temperature as a small parameter.
Store temperature in safetensors or model config.

## 050. Calibration
Use held-out validation data.
Freeze model weights.
Optimize temperature for NLL.
Evaluate Brier before scaling.
Evaluate Brier after scaling.
Check MCC remains unchanged.
Check SN34 improves.
Avoid per-dataset temperature unless package behavior is justified.
Use one global temperature for V1.
Consider modality-specific temperature for video later.

## 051. Training Metrics
Track train loss.
Track validation loss.
Track accuracy.
Track balanced accuracy.
Track MCC.
Track Brier.
Track SN34 score approximation.
Track ROC-AUC for analysis.
Track PR-AUC for analysis.
Track real false positives.
Track synthetic false negatives.
Track semisynthetic false negatives.
Track per-dataset score.
Track calibration curve.
Track expected calibration error.

## 052. Experiment Tracking
Use local JSON logs at minimum.
Use W&B only in training, not in submitted model.
Record git commit for training code.
Record dataset config versions.
Record dataset revisions when possible.
Record model hyperparameters.
Record augmentation policy.
Record checkpoint hash.
Record validation metrics.
Record GASBench result path.
Record package hash.

## 053. Benchmark Commands
Run debug first.
Command: `gasbench run --image-model ./image_detector_v1 --debug --cache-dir /data/sn34/gasbench_cache`.
Run small second.
Command: `gasbench run --image-model ./image_detector_v1 --small --cache-dir /data/sn34/gasbench_cache`.
Run full third.
Command: `gasbench run --image-model ./image_detector_v1 --full --cache-dir /data/sn34/gasbench_cache`.
Run GAS-only fourth.
Command: `gasbench run --image-model ./image_detector_v1 --gasstation-only --cache-dir /data/sn34/gasbench_cache`.
Use `--results-dir artifacts/benchmarks`.
Use `--run-name` when available.
Keep parquet records.
Inspect per-dataset results.

## 054. Benchmark Acceptance Gates
Gate 1: model loads locally.
Gate 2: debug completes.
Gate 3: small completes.
Gate 4: small accuracy is above entrance threshold.
Gate 5: small Brier is not near random.
Gate 6: full completes.
Gate 7: full SN34 score beats previous model.
Gate 8: GAS-only score is acceptable.
Gate 9: inference time is acceptable.
Gate 10: package has no blocked imports.
Only after all gates should model be pushed.

## 055. Packaging Commands
Enter model directory.
Run `zip -r ../image_detector_v1.zip model_config.yaml model.py model.safetensors`.
Do not include training data.
Do not include optimizer states.
Do not include huge unused checkpoints.
Do not include notebooks.
Do not include cache files.
Do include any config JSON required by model code.
Do include local architecture code inside `model.py` when possible.
Do test the package directory before zipping.
Do keep a package hash.

## 056. Push Commands
Activate BitMind virtual environment.
Run `cd /home/sina/projects/BitMind_discriminator/bitmind-subnet`.
Run `source .venv/bin/activate`.
Push image with `gascli d push --image-model /path/to/image_detector_v1.zip --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY --netuid 34`.
Use mainnet netuid `34`.
Local config says testnet UID is `379`.
Verify current testnet details before using testnet.
Do not use stale netuid `168` without verification.
Do not push unbenchmarked packages.

## 057. Performance Commands
Run `gascli d perf --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY`.
Run `gascli d perf --modality image --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY`.
Use `--vertical general` if needed.
Use `--vertical human` only for image/video human vertical.
Record every run ID.
Record status transitions.
Record SN34 score.
Record MCC.
Record Brier.
Compare against local results.

## 058. Weekly Loop
Pull newest GAS-Station data.
Update local dataset manifest.
Train or fine-tune from best checkpoint.
Run internal validation.
Calibrate.
Run GASBench small.
Run GASBench full or targeted.
Compare against current deployed model.
Push only if better.
Archive old model.
Archive new model.
Archive benchmark JSON.
Write weekly report.

## 059. Daily Development Loop
Start with one experiment goal.
Run a small training slice.
Validate quickly.
Fix data issues first.
Fix model issues second.
Fix calibration third.
Run GASBench only after internal validation improves.
Do not waste benchmark time on broken models.
Keep a changelog.
Keep the best checkpoint immutable.

## 060. Error Analysis
Load `records.parquet` from GASBench results.
Group by dataset.
Group by media type.
Group by generator metadata if available.
Find worst real datasets.
Find worst synthetic datasets.
Find worst semisynthetic datasets.
Find overconfident false positives.
Find overconfident false negatives.
Add hard negatives to next training batch.
Do not blindly increase model size before error analysis.

## 061. Data Leakage Controls
Do not train on private holdouts.
Do not use benchmark result rows as training labels unless they are public data.
Deduplicate train vs validation.
Deduplicate public benchmark-like data where possible.
Do not memorize file paths.
Do not include lookup tables.
Do not include hashes of benchmark samples.
Do not cheat.
SN34 blocks suspicious submissions.
The goal is real generalization.

## 062. Security And Sandbox
`model.py` cannot use network imports.
`model.py` cannot use system calls.
`model.py` cannot use dynamic code execution.
`model.py` cannot use serialization libraries like pickle.
`model.py` cannot use arbitrary import mechanisms.
Use only allowed imports.
Keep `model.py` simple.
Keep `load_model` deterministic.
Keep model construction explicit.
Avoid anything that looks like evasion.

## 063. Runtime Constraints
Entrance exam has a wall-clock timeout.
Full benchmark has a wall-clock timeout per modality.
Huge ensembles may fail runtime constraints.
DINOv3-7B may be too heavy.
DINOv3-Large is the realistic starting point.
Use bf16 for memory.
Use fixed input size.
Avoid excessive test-time augmentation in submitted model.
TTA may improve score but may hurt runtime.
Only add TTA after measuring.

## 064. Hardware Plan
Minimum serious image training should use one strong NVIDIA GPU.
Consumer 24 GB GPU may train small or partially frozen models.
48 GB GPU is better for DINOv3-Large.
A100 or H100 is better for full fine-tuning and high resolution.
Use rented GPU if local hardware is insufficient.
Use gradient accumulation when batch size is small.
Use bf16 when stable.
Use checkpointing when memory-bound.
Use mixed precision carefully.

## 065. First 7 Days
Day 1: install BitMind and GASBench.
Day 1: create project directory.
Day 1: create V0 package.
Day 1: run GASBench debug.
Day 2: build image data manifest.
Day 2: download small slices of Tier 0 and Tier 1 image data.
Day 2: train tiny baseline.
Day 3: build DINOv3 Expert A training loop.
Day 3: train on small curated mix.
Day 4: expand data.
Day 4: add augmentations.
Day 5: run internal validation.
Day 5: calibrate.
Day 6: run GASBench small.
Day 7: fix failures and prepare V1.

## 066. First 14 Days
Day 8: run GASBench full.
Day 8: inspect per-dataset failures.
Day 9: retrain Expert A with hard negatives.
Day 10: package V1.
Day 10: run debug and small again.
Day 11: push only if strong.
Day 12: start Expert B design.
Day 13: train Expert B on high-res or hard augmentations.
Day 14: validate Expert B separately.

## 067. First 30 Days
Week 1 goal is package correctness and V1 baseline.
Week 2 goal is strong one-DINO image model.
Week 3 goal is two-DINO ensemble.
Week 4 goal is stable push and weekly refresh process.
Video research begins only after image is submitted or clearly benchmark-stable.
Audio research begins only after video has a baseline.
Every week should produce one benchmark report.
Every model version should have a package hash.

## 068. Video Phase Architecture
Use DINOv3 or strong image encoder per frame.
Sample 16 frames first.
Use 224 or 256 resolution first.
Extract frame features.
Aggregate with mean pooling for baseline.
Add temporal transformer for V2.
Add motion/consistency branch later.
Output binary logits.
Train on real, synthetic, and semisynthetic video.
Use `gasstation/gs-videos-v3` for freshness.
Use semisynthetic video as synthetic label.

## 069. Video Phase Data
Use GAS-Station videos first.
Use `bitmind/bm-eidon-video` as real.
Use `facebook/PE-Video` as real.
Use `bitmind/UCF101Fullvideo` as real.
Use `bitmind/klingai-videos` as synthetic.
Use `bitmind/VidProM` as synthetic.
Use `bitmind/aislop-videos` as synthetic.
Use `hi-paris/FakeParts` for synthetic and semisynthetic.
Use `faridlab/deepaction_v1` for broad real and synthetic.
Use `bitmind/semisynthetic-video`.

## 070. Audio Phase Architecture
Start with spectrogram CNN baseline.
Then use wav2vec2-like feature encoder.
Then use anti-spoofing architecture if results justify it.
Input is 6 seconds.
Output binary logits.
Track language and source diversity.
Do not mix sampling rates incorrectly.
Calibrate final logits.
Run GASBench audio small before pushing.

## 071. Deployment Philosophy
Discriminator mining is model submission.
There is no always-on discriminator axon to maintain.
Your operating burden is training, packaging, benchmarking, and pushing.
Your competitive edge is data refresh speed.
Your competitive edge is calibration.
Your competitive edge is robust architecture.
Your competitive edge is failure analysis.
The project should be built like a model factory.

## 072. Economic Philosophy
Winner-take-all means weak models are mostly noise.
Do not spend mainnet fees or effort on weak submissions.
Use testnet if practical and current.
Use local benchmark before network push.
Push fewer but stronger models.
If a new model does not beat the old one, do not push it.
If a model improves MCC but worsens Brier badly, do not push it.
If a model improves Brier but loses many hard fakes, do not push it.

## 073. Missing Items To Build
Need a data manifest builder.
Need a dataset sampler.
Need a deduplication tool.
Need training loop.
Need validation loop.
Need SN34 score calculator.
Need calibration script.
Need packaging script.
Need GASBench runner script.
Need benchmark parser.
Need weekly report generator.
Need model registry.
Need artifact hash tracker.

## 074. Data Manifest Requirements
Every sample needs `path`.
Every sample needs `label_binary`.
Every sample needs `media_type_original`.
Every sample needs `dataset_name`.
Every sample needs `dataset_path`.
Every sample needs `split`.
Every sample needs `source_format`.
Every sample should have `generator_model` if available.
Every sample should have `generator_hotkey` if available.
Every sample should have `iso_week` if available.
Every sample should have perceptual hash if image.
Every sample should have duration if video or audio.

## 075. Deduplication Requirements
Use perceptual hash for images.
Use clip/frame hash for videos.
Use audio fingerprint or waveform hash for audio.
Remove exact duplicates.
Flag near duplicates.
Prevent train-validation leakage.
Prevent validation-public benchmark leakage where possible.
Track duplicate groups.
Do not delete raw files blindly.
Store dedup decisions in metadata.

## 076. Training Implementation Requirements
Use deterministic seeds.
Use reproducible configs.
Use class-balanced sampling.
Use dataset-balanced sampling.
Use mixed precision.
Use gradient clipping.
Use cosine learning rate schedule.
Use warmup.
Use early stopping only if validation is stable.
Save best checkpoint by SN34 score.
Save best checkpoint by Brier as secondary.
Save last checkpoint.

## 077. Suggested Hyperparameters V1
Resolution: 288.
Batch size: as large as GPU allows.
Optimizer: AdamW.
Learning rate head: `1e-4`.
Learning rate backbone: `1e-5` or lower.
Weight decay: `0.02`.
Warmup: 1 epoch or 5 percent steps.
Epochs: start with 3 to 5 on large data.
Loss: cross entropy or focal loss.
Focal gamma: 2.0 if using focal.
Label smoothing: 0.02 to 0.05.

## 078. Suggested Hyperparameters V2
Expert A resolution: 288.
Expert B resolution: 448 if feasible.
Expert A augmentation: moderate.
Expert B augmentation: hard.
Fusion weights: start `0.5/0.5`.
Temperature initial value: `1.0`.
Calibration optimizer: LBFGS or Adam.
Calibration objective: NLL.
Final metric: SN34 approximation.
Final gate: GASBench full.

## 079. Model Package Implementation Notes
Avoid dependency on external DINO code that is not importable in sandbox.
If using `transformers`, include config if needed.
If using `timm`, ensure architecture can be constructed offline.
If using custom modules, define them in `model.py`.
Load weights with `safetensors.torch.load_file`.
Use `strict=True` unless you deliberately handle missing keys.
Set `model.eval()`.
Disable gradients in inference.
Avoid Python features blocked by static analyzer.

## 080. Benchmark Result Review
Open `results.json`.
Open `summary.txt`.
Open `records.parquet`.
Review overall score.
Review binary MCC.
Review binary Brier.
Review per-source accuracy.
Review per-dataset results.
Review runtime.
Review skipped samples.
Review errors.
Review gasstation generator stats if present.
Create a failure CSV.

## 081. Push Checklist
Package exists.
Package hash recorded.
Package unzips cleanly.
Package contains config.
Package contains model code.
Package contains safetensors.
Package passes debug.
Package passes small.
Package completes full.
Package has acceptable runtime.
Wallet exists.
Hotkey exists.
Hotkey is registered.
Correct netuid is selected.
Push command is dry-reviewed.

## 082. Mainnet Checklist
Confirm wallet name.
Confirm hotkey name.
Confirm hotkey registration on netuid 34.
Confirm current chain endpoint.
Confirm model package path.
Confirm local benchmark result path.
Confirm package hash.
Confirm no stale model is selected.
Confirm no audio model is accidentally included with human vertical.
Run push.
Record upload result.
Record model metadata.
Run performance command later.

## 083. Testnet Checklist
Confirm current BitMind testnet netuid.
Local code says testnet UID is 379.
Do not assume old 168 value.
Confirm via current docs or Discord.
Get testnet TAO if needed.
Register hotkey on testnet.
Push test package.
Check performance.
Use testnet to validate workflow.
Do not treat testnet score as mainnet guarantee.

## 084. Weekly Report Template
Report date.
Current deployed model.
New candidate model.
Datasets added.
GAS-Station week added.
Training changes.
Augmentation changes.
Calibration temperature.
Internal validation metrics.
GASBench small metrics.
GASBench full metrics.
GASBench gasstation-only metrics.
Decision: push or hold.
Reason for decision.
Next action.

## 085. Architecture Risks
Two DINOv3 experts may be too heavy.
High resolution may exceed runtime budget.
Package may fail sandbox if imports are not allowed.
Transformers model loading may require external config.
Large safetensors files may upload slowly.
Ensemble may improve MCC but worsen Brier.
Overtraining on GAS-Station may hurt holdouts.
Overtraining on faces may hurt broad domains.
Overtraining on synthetic artifacts may hurt new generators.
Calibration can overfit if validation is too small.

## 086. Mitigations
Start with one expert.
Benchmark runtime early.
Use smaller DINOv3 variant if needed.
Keep model code simple.
Bundle required configs.
Use bf16.
Use no TTA initially.
Use balanced validation.
Use holdout-like internal split.
Use weekly but conservative pushes.
Track every model version.

## 087. What Success Looks Like
Model passes `--debug`.
Model passes `--small`.
Model completes `--full`.
Model has strong MCC.
Model has strong Brier.
Model does not collapse on semisynthetic.
Model does not false-positive real photos heavily.
Model does not fail on GAS-Station.
Model uploads successfully.
Model enters benchmark queue.
Model gets successful performance rows.
Weekly refresh improves or maintains score.

## 088. What Failure Looks Like
Model cannot load in GASBench.
Model uses blocked import.
Model expects float input but receives uint8.
Model returns probabilities instead of logits and calibration suffers.
Model outputs wrong shape.
Model fails entrance exam.
Model times out.
Model has high accuracy but poor Brier.
Model performs well only on one dataset.
Model fails semisynthetic.
Model overfits old GAS-Station.
Model score drops after push.

## 089. Immediate Next Build Tasks
Create `sn34_discriminator` directory.
Create V0 package template.
Run V0 through GASBench debug.
Create image manifest script.
Create image training config.
Create DINOv3 Expert A module.
Create validation metric script.
Create calibration script.
Create packaging script.
Create benchmark runner script.
Train V1.
Benchmark V1.
Then decide push.

## 090. Final Recommendation
Build image-first.
Use binary Safetensors package.
Use two DINOv3 experts as the competitive target.
Train semisynthetic as synthetic.
Evaluate semisynthetic separately.
Optimize SN34 score.
Calibrate every final model.
Run GASBench before every push.
Push only strong models.
Refresh with GAS-Station weekly.
Add video only after image is stable.
Add audio last.

## 091. Minimal Command Timeline
`cd /home/sina/projects/BitMind_discriminator/bitmind-subnet`
`./install.sh --no-system-deps`
`source .venv/bin/activate`
`gascli --help`
`cd /home/sina/projects/BitMind_discriminator/gasbench`
`pip install -e .`
`gasbench --help`
`mkdir -p /home/sina/projects/BitMind_discriminator/sn34_discriminator`
`gasbench run --image-model ./image_detector_v0 --debug`
`gasbench run --image-model ./image_detector_v1 --small`
`gasbench run --image-model ./image_detector_v1 --full`
`zip -r ../image_detector_v1.zip model_config.yaml model.py model.safetensors`
`gascli d push --image-model /path/to/image_detector_v1.zip --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY --netuid 34`
`gascli d perf --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY`

## 092. Data Command Ideas
Use GASBench itself for benchmark caching.
Use Hugging Face dataset IDs from YAML for training pulls.
Use `datasets.load_dataset` for parquet datasets.
Use `huggingface_hub.snapshot_download` for archive datasets.
Use sample caps for early experiments.
Use full data only after the training loop is stable.
Use file manifests instead of repeatedly scanning directories.
Use checksum manifests for reproducibility.

## 093. Image Training Order
Train on small curated set first.
Add GAS-Station early.
Add broad real data.
Add broad synthetic data.
Add semisynthetic data.
Add 34data breadth later.
Add hard augmentations later.
Add high resolution later.
Add second expert after first expert is stable.
Add heterogeneous branch only after second expert works.

## 094. Video Training Order
Build frame image baseline.
Train frame classifier on extracted frames.
Aggregate frame logits by mean.
Benchmark quickly.
Add temporal head.
Add semisynthetic video.
Add GAS-Station videos.
Optimize runtime.
Package as video model.
Benchmark video small.
Push only if strong.

## 095. Audio Training Order
Build spectrogram baseline.
Train on balanced real and synthetic audio.
Validate on ASVspoof-style data.
Calibrate.
Benchmark audio small.
Only then consider push.
Do not let audio distract from image.

## 096. Open Questions
Confirm current testnet netuid before use.
Confirm current server-side max model size.
Confirm current allowed import analyzer behavior with chosen DINOv3 implementation.
Confirm whether multiple submissions per modality per hotkey are active server-side.
Confirm practical runtime of two-DINOv3 ensemble in cloud benchmark.
Confirm whether human vertical is worth a separate model.
Confirm whether GAS-Station latest download flag should be used in weekly loop.

## 097. Decision Rules
If package fails debug, fix package.
If package passes debug but fails small, improve model.
If small passes but full fails, inspect dataset failures.
If full is strong but Brier is poor, calibrate.
If MCC is poor, improve data and architecture.
If semisynthetic is poor, oversample semisynthetic.
If real false positives are high, add real data and adjust threshold through calibration.
If synthetic false negatives are high, add recent synthetic and hard negatives.
If runtime is high, reduce resolution or experts.

## 098. Long-Term Architecture
Build a model registry.
Build an experiment registry.
Build a data registry.
Build an artifact registry.
Build an automated weekly data refresh job.
Build an automated benchmark job.
Build an automated report job.
Build a manual approval gate before push.
Never fully automate mainnet push without review.

## 099. End State
The end state is not one model.
The end state is a repeatable SN34 discriminator factory.
It ingests fresh GAS data.
It trains robust detectors.
It calibrates outputs.
It benchmarks locally.
It packages safely.
It pushes selectively.
It monitors performance.
It learns from failures.
It expands from image to video to audio.
It competes continuously.

