# BitMind SN34 Discriminator Final Architecture

## Purpose
This document defines the 2026 architecture for the SN34 discriminator project.
It focuses on system design, model design, data design, packaging design, and operational design.
Use `docs/plan_final.md` for strategic rules.
Use `docs/todos_final.md` for implementation order.

## System Architecture
The project is a model factory.
The project is not a notebook collection.
The project is not a live inference service.
The project produces discriminator model packages.
The project benchmarks those packages locally.
The project pushes only selected packages to SN34.
The project monitors network results and refreshes weekly.

## Top-Level Subsystems
Subsystem 1 is environment and repo verification.
Subsystem 2 is data acquisition.
Subsystem 3 is data audit and manifesting.
Subsystem 4 is deduplication and split generation.
Subsystem 5 is model training.
Subsystem 6 is validation and scoring.
Subsystem 7 is calibration.
Subsystem 8 is package rendering.
Subsystem 9 is package validation.
Subsystem 10 is GASBench benchmarking.
Subsystem 11 is push and monitoring.
Subsystem 12 is weekly refresh and drift response.

## Canonical Project Tree
Create `sn34_discriminator/`.
Create `sn34_discriminator/README.md`.
Create `sn34_discriminator/pyproject.toml`.
Create `sn34_discriminator/.env.example`.
Create `sn34_discriminator/configs/data/`.
Create `sn34_discriminator/configs/train/`.
Create `sn34_discriminator/configs/model/`.
Create `sn34_discriminator/configs/benchmark/`.
Create `sn34_discriminator/src/sn34disc/data/`.
Create `sn34_discriminator/src/sn34disc/models/`.
Create `sn34_discriminator/src/sn34disc/training/`.
Create `sn34_discriminator/src/sn34disc/evaluation/`.
Create `sn34_discriminator/src/sn34disc/calibration/`.
Create `sn34_discriminator/src/sn34disc/packaging/`.
Create `sn34_discriminator/src/sn34disc/benchmark/`.
Create `sn34_discriminator/src/sn34disc/monitoring/`.
Create `sn34_discriminator/scripts/`.
Create `sn34_discriminator/packages/`.
Create `sn34_discriminator/artifacts/manifests/`.
Create `sn34_discriminator/artifacts/checkpoints/`.
Create `sn34_discriminator/artifacts/calibration/`.
Create `sn34_discriminator/artifacts/packages/`.
Create `sn34_discriminator/artifacts/benchmarks/`.
Create `sn34_discriminator/artifacts/reports/`.
Create `sn34_discriminator/artifacts/registry/`.
Create `sn34_discriminator/metadata/`.
Create `sn34_discriminator/runs/experiments/`.
Create `sn34_discriminator/runs/packages/`.
Create `sn34_discriminator/runs/benchmarks/`.
Create `sn34_discriminator/runs/submissions/`.
Create `sn34_discriminator/runs/reports/`.
Create `sn34_discriminator/docs/model_cards/`.
Create `sn34_discriminator/docs/data_cards/`.
Create `sn34_discriminator/docs/runbooks/`.
Use notebooks only for exploration.
Do not make notebooks part of production retraining.

## Environment Design
Use one environment for BitMind/GAS CLI if needed.
Use one environment for GASBench if needed.
Use one training environment for DINOv3 and heavy ML dependencies.
Do not require training-only dependencies in submitted package.
Training may use `datasets`, `huggingface_hub`, `albumentations`, `kornia`, `peft`, `mlflow`, `wandb`, and analysis libraries.
Submitted `model.py` may only use allowed sandbox imports.
Use Python 3.10 or newer.
Use PyTorch compatible with DINOv3.
Use `transformers` new enough for DINOv3.
Use `timm` only if selected architecture needs it.
Use `safetensors` for all submitted weights.
Use CUDA for training.
Use bf16 where stable.
Use gradient accumulation when memory constrained.
Use gradient checkpointing for large models if needed.

## Environment Variables
Define `SN34_ROOT=/home/sina/projects/BitMind_discriminator`.
Define `BITMIND_REPO=/home/sina/projects/BitMind_discriminator/bitmind-subnet`.
Define `GASBENCH_REPO=/home/sina/projects/BitMind_discriminator/gasbench`.
Define `PROJECT_ROOT=/home/sina/projects/BitMind_discriminator/sn34_discriminator`.
Define `DATA_ROOT=/data/sn34`.
Define `HF_HOME=/data/sn34/hf_cache`.
Define `HF_DATASETS_CACHE=/data/sn34/hf_cache/datasets`.
Define `HUGGINGFACE_HUB_CACHE=/data/sn34/hf_cache/hub`.
Define `GASBENCH_CACHE=/data/sn34/gasbench_cache`.
Define `WALLET_NAME=`.
Define `WALLET_HOTKEY=`.
Define `NETUID=34`.
Do not commit real secrets.

## Data Architecture
Raw data lives outside git.
Processed data lives outside git.
Manifests live inside artifacts.
Dataset audit lives in metadata.
Dataset cache lives under `/data/sn34`.
GASBench cache lives under `/data/sn34/gasbench_cache`.
Hugging Face cache lives under `/data/sn34/hf_cache`.
Every sample should be represented in a manifest.
Every manifest should be immutable once used.
Every training run should reference manifest hashes.
Every package should reference checkpoint and calibration hashes.
Every benchmark should reference package hash.

## Data Manifest Schema
Use Parquet as primary manifest format.
Use CSV only for inspection.
Use JSONL only for logs.
Each row needs `sample_id`.
Each row needs `local_path` or resolvable remote reference.
Each row needs `dataset_name`.
Each row needs `dataset_repo`.
Each row needs `source_format`.
Each row needs `modality`.
Each row needs `media_type_original`.
Each row needs `label_binary`.
Each row needs `split`.
Each row needs `sha256` when local.
Each image row should include `phash`.
Each image row should include `width`.
Each image row should include `height`.
Each row should include `file_size_bytes`.
Each row should include `hf_revision`.
Each GAS-Station row should include `gasstation_iso_week`.
Each GAS-Station row should include `generator_hotkey` if available.
Each row should include `generator_model` if available.
Each row should include `created_at` if available.
Each row should include `license_note`.
Each video row should include duration.
Each video row should include frame count if known.
Each audio row should include duration.
Each audio row should include sample rate.

## Dataset Audit Schema
Create `metadata/dataset_audit.csv`.
Include `dataset_id`.
Include `modality`.
Include `source`.
Include `license`.
Include `license_url`.
Include `gated`.
Include `requires_hf_token`.
Include `commercial_use_notes`.
Include `training_allowed`.
Include `redistribution_allowed`.
Include `revision`.
Include `download_date`.
Include `sample_count_available`.
Include `sample_count_used`.
Include `cap_reason`.
Include `risk_level`.
Include `notes`.
No Tier 0 or Tier 1 large training should run without audit rows.

## Image Model Architecture
The image model accepts `[B, 3, H, W]` uint8 RGB input.
The image model casts input internally.
The image model divides by `255.0`.
The image model applies verified mean and std internally.
The image model outputs `[B, 2]` raw logits.
The image model never applies final softmax.
The first serious backbone is DINOv3 ViT-L if feasible.
The fallback backbone is DINOv3 ViT-B.
The high-end ship candidates are DINOv3 ViT-H+ at `512` and DINOv3-7B at `288/384`; both are measured F.3 rental branches after F.2 readiness, not research-only. Either may replace the Slot 2 default if it beats the F.2 DINOv3-L winner on calibrated SN34 and Brier and passes ZIP, runtime, and parity gates.
Proof-only DINOv3-B runs are allowed to validate the pipeline.
Proof-only DINOv3-B runs are not final candidate evidence if synthetic coverage is narrow.
Candidate DINOv3 runs require broader pure synthetic coverage before any serious push decision.
Input resolution starts at `288`.
Cheaper baseline may use `224` or `256`.
High-resolution expert tests `384`, `448`, and gated `512`.
Use dimensions divisible by patch size `16`.
Do not use `488` for ViT/16; use clean multiples such as `288`, `384`, `448`, or `512`.
Resolution is not selected by training GPU size.
Resolution is selected by calibrated SN34, Brier/ECE, train-package parity, and GASBench batched inference.
Every accepted inference resolution has its own calibrator.
Changing resolution invalidates prior train-package parity and calibration.
Compare resize strategies: center crop, squish/direct resize, and random resized crop.
Current local lock is `288 + squish`.
Letterbox was tested as a diagnostic and did not beat `288 + squish`.
`320 + squish` slightly helped the old frozen CLS reference but did not beat the current `mil_topk + hard_bucket` candidate.
The selected resize strategy must be mirrored exactly in package code.

## DINOv3 Feature Design
Use CLS token.
Use register tokens if present.
Use mean patch token pooling.
Use token-ranked patch pooling.
Use patch-aware pooling as a first-class branch because DINOv3 cross-generator evidence shows authenticity cues are distributed in patch tokens.
Concatenate selected representations.
Feed into binary MLP head.
Keep the head small.
Use dropout only during training.
Remove or disable dropout during eval.
Compare CLS-only, CLS plus mean patch, and MAC head.
Compare attention pooling as a separate head mode.
Compare MAC against MIL top-k before locking the final C.2 head.
MIL top-k applies a shared patch classifier, ranks patches by synthetic evidence, averages the top `max(8, ceil(0.1 * N_patches))`, and fuses patch evidence with global logits.
Current local C.2 head lock is `mil_topk`.
Current local C.2 sampler lock is `hard_bucket`.
Current local C.2 loss lock is forensic loss with focal gamma `2.0`.
Current local C.2 tuning lock is `layernorm`.
Current local C.2 score is SN34 `0.887507` on locked `288+squish` validation after DCPT L2 and C.2.11 calibration.
Current calibrator is temperature `0.726509` with bias `[+0.049239, -0.049239]`, using project convention `z_cal = z / T + bias_calib`.
Current V1 package default is DINOv3-L, `288+squish`, `mil_topk`, LayerNorm-only deltas, DCPT L2 training evidence, and calibrated raw logits.
Do not change the V1 package default to high resolution, multiview, MetaCLIP2, H+, or 7B until the current package passes Block E and the new branch passes fresh calibration, train-package parity, and GASBench timing.
Keep the simplest head that wins validation SN34.

## Token Ranking
Token ranking selects informative patch tokens.
Input is DINOv3 hidden state.
Remove CLS token.
Separate register tokens if present.
Identify patch tokens.
Score patch tokens by L2 norm first.
Optionally score by distance from mean token.
Optionally score by learned attention score.
Keep top 50 percent first.
Average selected tokens.
Concatenate selected average with CLS and register summary.
Gate token ranking by validation result.
Disable token ranking if it hurts SN34 or calibration.

## Synthetic Coverage Gate

The architecture separates proof data from candidate data.
Proof data is allowed to be small.
Proof data is used to validate loaders, training code, metrics, calibration, package checks, and benchmark wiring.
Proof data is not used to justify mainnet push.
Proof data is not used to justify DINOv3-L full fine-tune.
Proof data is not used to justify DINOv3-H, 7B, MetaCLIP2, or ensemble spend.
Candidate data must include broad pure synthetic coverage.
Candidate data must include broad real coverage.
Candidate data must include semisynthetic and hard-case coverage.
Candidate data must include fresh GAS-Station data when available.
Candidate data should include at least `5000` real images.
Candidate data should include at least `5000` pure synthetic images.
Candidate data should include at least `1000` semisynthetic or hard-case images.
Candidate data should include at least `5` synthetic generator families.
Candidate data should include at least `2` GAS-Station weeks when available.
Candidate data fails the gate if the positive class is dominated by one semisynthetic source.
Candidate data fails the gate if pure synthetic coverage is only GAS-Station smoke/debug data.
Reports must label runs as `proof`, `candidate`, or `submission`.
Only `candidate` and `submission` runs can feed push/no-push decisions.

## LoRA Design
Use LoRA after frozen baseline.
Train LoRA adapters and classification head.
For local or cheap sanity checks, rank `16` is acceptable.
For Block F paid DINOv3-L rental training, start RSLoRA at `r=32`, `alpha=64`, `use_rslora=True`.
For DINOv3-H+ rental training, start RSLoRA at `r=32`, `alpha=64`; test `r=64`, `alpha=64` only after r32 is stable.
Apply LoRA to attention and FFN/MLP linear modules if memory permits.
Fall back to attention q/k/v/o plus main MLP projections if all-linear is unstable.
Prefer merged LoRA weights for final package.
If using PEFT in training, merge or export weights so the submitted package does not import PEFT.
Verify merged package logits against training model logits.
Reject merge if max absolute logit difference exceeds tolerance.

## Loss Design
Use cross entropy as base loss.
Add Brier loss on synthetic probability.
Use `loss = ce + lambda_brier * brier`.
Start `lambda_brier=0.25`.
Test `lambda_brier=0.5`.
Do not exceed `1.0` until validated.
Optionally add focal loss if easy examples dominate.
When using focal loss, sweep gamma `1.0`, `1.5`, and `2.0` instead of hardcoding `2.0`.
Use focal alpha `0.5` as the first 2026-style trial.
Select focal gamma by calibrated SN34, not AUC or accuracy.
Optional pairwise AUC/ranking loss must be auxiliary only and capped at `auc_weight <= 0.05`.
Track CE and Brier separately.
Select checkpoints by SN34.
Do not select by accuracy only.

For Block F, prefer LPT-style pairwise training over heavier focal-first training.
Use clean and distorted views of the same image in the same batch.
Block F pairwise loss starts as `CE + 0.25*Brier + KL(clean, distorted) + MSE(logits_clean, logits_distorted)`.
The KL/MSE terms are included to improve robustness without deliberately over-sharpening logits.
Focal loss remains allowed, but only with an explicit Brier and calibrated-SN34 gate because SN34 penalizes poor calibration more than NTIRE ROC-AUC benchmarks do.

## Calibration Architecture
Use post-hoc calibration.
Freeze model.
Fit temperature on held-out calibration split.
Optionally fit two-class bias.
Treat calibrator as mandatory for pushed candidates.
Default calibrator is temperature plus two-class bias.
The calibrator is approximately four trainable scalar parameters.
Use SN34 formula with `alpha=1.2` and `beta=1.8`.
Because `beta=1.8` is greater than `alpha=1.2`, calibration is not optional.
Use NLL as primary calibration objective.
Report Brier before calibration.
Report Brier after calibration.
Report SN34 before calibration.
Report SN34 after calibration.
Save calibration parameters in safetensors or model config.
Embed calibration in package forward path.
Reject calibrator if SN34 worsens.
Reject calibrator if it increases overconfidence on hard false positives or false negatives.
Calibration is per `(resolution, head_mode, tuning_mode)`.
A calibrator fitted for one resolution or head is invalid after resolution/head/tuning changes.
Current project calibrator computes `z_cal = z / T + bias_calib`.
Fold this convention into a linear head with `W_new = W / T` and `b_new = b / T + bias_calib` when mathematically compatible.
Use the older pre-scale formula `b_new = (b + bias_calib) / T` only for calibrators explicitly saved with that convention.
Add scalar logit-shift calibration as the next calibration layer before any rental run.
The logit-shift branch follows `arXiv:2602.01973`, but it is accepted only by local Brier/SN34 evidence because the paper reports accuracy gains, not guaranteed Brier targets.
Compose shift as `z_cal = z / T + bias_calib - [alpha, -alpha]`.
Fit alpha on target-style samples such as `val_gas_recent + val_static`.
Reject scalar shift if any required slice regresses by more than `0.01` SN34 or if train-package parity changes beyond tolerance.

## Distortion Curriculum
Day-0 verification must grep `gasbench/src/gasbench/` for explicit augmentation constants.
If GASBench constants exist, training distortion configs mirror those constants.
If GASBench constants do not exist, use the ranges below as defaults.
Do not label DeeperForensics-style parameters as exact unless they are present in benchmark or validator code.
Use Level 0 clean.
Use Level 1 one mild distortion.
Use Level 2 one to three mild/moderate distortions.
Use Level 3 three to six moderate distortions.
Use Level 4 heavy but realistic transformations.
Families are JPEG/recompression, blur, resize/crop, noise, and recapture/display artifacts.
Use mild JPEG quality `75-95`.
Use moderate JPEG quality `45-85`.
Use heavy JPEG quality `25-60`.
Use mild blur sigma `0.2-0.8`.
Use moderate blur sigma `0.8-1.8`.
Use heavy blur sigma `1.8-3.0`.
Use mild noise sigma `2-8`.
Use moderate noise sigma `8-20`.
Use heavy noise sigma `20-35`.
Use mild downscale `0.75-1.0`.
Use moderate downscale `0.45-0.85`.
Use heavy downscale `0.25-0.60`.
Keep distortions realistic.
Do not destroy forensic signal early.
For the next C.2 path, implement L1 clean, L2 mild, L3 moderate, and L4 heavy using `torchvision.transforms.v2` where available.
Start with L2 default for training and keep normal calibration clean.
Accept augmentation only if distorted-slice SN34 improves without clean-slice SN34 regressing by more than `0.03`.
AugMix is optional and starts from canonical defaults `m=3`, `w=3`, `d=-1`.
Only sweep non-canonical AugMix values such as `m=6` after AugMix proves useful.
Pairwise distortion consistency is optional and LPT-inspired: forward clean and distorted views, add KL consistency, and reject if calibrated SN34 or Brier worsens.

## C.2 Training Defaults
Use AdamW with `betas=(0.9, 0.999)` and `eps=1e-8`.
Use parameter groups for weight decay.
Apply weight decay to Linear/Conv weights only.
Use no weight decay on bias, LayerNorm/norm, and register-token parameters.
Use `weight_decay=0.05` for frozen/head local training.
Use `weight_decay=0.02` for Block F full fine-tune.
Use `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` on CUDA.
Do not use fp16 for DINOv3.
Clip gradient norm at `1.0`.
Use gradient accumulation when local micro-batch is small.
Save best checkpoints by calibrated SN34.
Use gradient checkpointing when high resolution is VRAM-bound.
Do not use `torch.compile` before a clean non-compiled run and parity check.

## C.2 DataLoader Defaults
Default to `num_workers=4` on CUDA and reduce to `2` if CPU/RAM bound.
Use `pin_memory=True` on CUDA.
Use `persistent_workers=True` only when `num_workers > 0`.
Use `prefetch_factor=2` only when `num_workers > 0`.
Use `shuffle=False` when sampler is active.
Do not recompute SHA256 or pHash per epoch.

## C.2 Sequential Greedy Search Architecture
Do not sweep resolution, loss, sampler, head, tuning mode, and SWA jointly.
Lock one axis at a time by calibrated SN34.
First lock resolution.
Then lock loss.
Then lock augmentation.
Then lock family-diverse hard sampler.
Then lock head mode.
Then lock tuning mode.
Then test SWA or EMA.
Every stage records its report under `artifacts/reports/`.
Every locked candidate records manifest sha256, code hash, locked resolution, head mode, tuning mode, and calibrator mode.
LayerNorm-only tuning plus DCPT L2 won on `DINOv3-L + 288/squish + mil_topk + forensic gamma=2.0 + hard_bucket + augmentation=off`.
Multi-slice, held-out-family, document replay, C.2.11 calibration diagnostics, Block D package export, offline preflight, ZIP, and train-package parity are done for the current candidate. Current next execution step is Block E GASBench debug, not more architecture search.

Failure-directed research rule:
Do not add FGTS, PE/MetaCLIP2, LoRA, high resolution, or multiview until the current DCPT L2 LayerNorm winner has package and GASBench evidence. DCPT is already part of the current winner.
If distorted or low-quality slices fail, use DCPT-style clean/degraded consistency because it is training-only and adds no package inference cost.
If held-out-generator or generator-family slices fail, use data family/type balancing first, then test FGTS or a heterogeneous frozen backbone.
If Brier or ECE fails, fix calibration before architecture.

FGTS/Fisher token selection:
Treat FGTS as a patch-token A/B against `mil_topk`, not as a replacement default.
Try top-K patch-token pooling with K values `10`, `25`, and `50`.
Lock only if calibrated SN34 or LOGO improves without Brier regression.

Generator taxonomy:
Manifests and reports should include `generator_family_type` where possible.
Use first-pass values `diffusion_unet`, `diffusion_dit`, `flow_matching`, `gan`, `autoregressive`, `var`, `face_swap`, `inpainting_edit`, and `unknown`.
Manifests and reports should include `deepfake_type` where possible.
Use first-pass values `full_synthesis`, `face_swap`, `face_reenactment`, `document`, `satellite_remote`, `semisynthetic`, `localized_edit`, and `unknown`.
Use these fields for B.2 data audit, sampler diagnosis, replay balancing, and LOGO interpretation.

## Rental Backbone Policy
DINOv3-L remains the first serious rented-GPU backbone.
H100/A6000/A100 rental changes feasible training batch size, high-resolution debug speed, and full/LoRA fine-tune feasibility.
Rental VRAM does not remove package inference, ZIP size, train-package parity, or GASBench runtime gates.
DINOv3-H+, DINOv3-7B, MetaCLIP2/SigLIP2, dynamic resolution, deep supervision, SCL, PPL, and drop-path belong to Block F/F+ after DINOv3-L has a package-safe candidate.
Do not promote a larger backbone until DINOv3-L has passed package preflight and GASBench gates or the user explicitly approves a research rental branch.
LoRA is a Block F experiment, not the current V1 package default.
Use RSLoRA for rental LoRA runs. F.2 starts DINOv3-L at `r=32`, `alpha=64`, `use_rslora=True`; `r=16` is no longer the default paid-rental pass. DINOv3-H+ starts at `r=32`, `alpha=64`, and only tests `r=64`, `alpha=64` if stable.
Merge LoRA before export and never import PEFT in submitted package code.
High-resolution `384/448/512`, dynamic training, and multiview/TTA are Block F/F+ branches that must pass runtime, calibration, and train-package parity before package use.
Horizontal flip or crop/direct-resize multiview fuses logits before softmax, then calibrates the fused logits.
Do not use probability averaging for model or view fusion.
For expert fusion, prefer evidence-space fusion: compute `logit_fake - logit_real` per expert, learn weights on the calibration split, then recalibrate the fused evidence/logits.
Prefer DINOv3-H+ at `512` as the primary high-resolution scale branch. It is the highest-EV large single-backbone candidate because it gives 1024 ViT/16 patch tokens, keeps package size practical, and aligns with NTIRE 2026 high-resolution DINOv3 evidence.
After F.2 code readiness and one DINOv3-L RSLoRA run, measure three aggressive lanes if rental compute is available: DINOv3-H+@512, DINOv3-7B, and heterogeneous two-expert fusion. These are separate lanes; do not let H+ or 7B replace fusion by assumption.
Try a heterogeneous DINOv3-L/H+/7B plus MetaCLIP2/SigLIP2/PE route as a primary SN34/Brier branch after F.2 because decorrelated logits can improve calibration and Brier when fused in logit space.
C-RADIOv4-H is allowed as an optional F.3b/F+ research expert only. It is real and potentially useful for dense/any-resolution decorrelation, but it is not the primary required Expert B until it beats MetaCLIP2/PE or DINO-only fusion on Brier/SN34 and package safety.
A 7B-class route is allowed by SN34 package rules if it loads offline, emits deterministic raw logits, passes parity, and finishes GASBench. It is a serious measured rental branch, not a default ship target.
7B may replace H+ only if it beats H+ by at least `0.005` calibrated SN34, has Brier no worse than H+, proves ZIP/upload viability, and estimates a full 55k image benchmark with runtime margin.
Do not use arbitrary `1100` resolution. If very-high-resolution research is attempted, use deterministic multiples of 16 such as `1024` or `1152`, and keep them research-only unless runtime, parity, and calibration pass.
Mixed-size training is allowed in Block F with resolution buckets such as `288/384/448/512`; submitted package inference must lock one deterministic resolution or one deterministic multiview schedule and must be freshly calibrated.
F.2 rental training uses MAC as the primary DINOv3 head. `mil_topk` remains a comparison branch because it won locally under LayerNorm-only, but Block F does not assume the local winner remains best after RSLoRA and dynamic-resolution training.
F.2 rental training uses LPT-style clean/distorted pairs with KL `0.5`, feature MSE `0.25`, Brier `0.25`, PPL-style Random Patch Replacement plus patch-wise contrastive training, AuxFFN feature correction, supervised contrastive auxiliary weight around `0.05`, deep supervision on the last 4 layers, drop path around `0.1`, and a raw/EMA/BEMA/SWA checkpoint race.
Patch-level MIL supervision, SimLBR/LBR-style real-boundary regularization, and DOCL-style multi-layer feature consistency are Block F/F+ fixes for observed failures, not V1 defaults.

## Two-Expert Architecture
Expert A is the broad DINOv3 route.
Expert A starts as DINOv3-L RSLoRA and can scale to DINOv3-H+ at `512`.
Expert A uses MAC as the primary head and trains on broad real/synthetic/semisynthetic data with GAS caps.
Expert A uses dynamic resolution and LPT-style clean/distorted training.
Expert B is the decorrelated route: high-resolution DINOv3-H+, DINOv3-7B, MetaCLIP2/SigLIP2/PE, or optional C-RADIOv4-H research if it proves useful.
Expert B overweights remaining hard cases such as document fakes, FFPP/face-swap, receipts-i2i, Nano-Banana, and fresh GAS.
Expert B uses stronger distortions or different backbone priors.
Both experts output `[B, 2]` logits.
Fuse in evidence/logit space, not probability space.
Start fusion weights at `0.5/0.5` only as initialization.
Tune weights on calibration data.
Calibrate after fusion.
Benchmark runtime before push.
Do not deploy two-expert model if one-expert model has not cleared all package gates.

## GLASS And Locate-Then-Examine
GLASS route processes global view and local crops.
Locate-then-examine uses global model to select suspicious regions.
Stage 1 runs global DINOv3 at 288.
Stage 1 produces logits and patch suspiciousness.
Stage 2 crops suspicious regions from original image.
Stage 2 processes crops at higher resolution.
Fuse global and local logits.
Use four local crops first.
Use nine local crops only if runtime allows.
Treat this as V2.5 or V3, not V1.

## MetaCLIP2 Branch
Use MetaCLIP2 as the preferred heterogeneous branch if available.
Use `facebook/metaclip-2-worldwide-huge-quickgelu` as the primary MetaCLIP2 heterogeneous branch.
Use `facebook/metaclip-2-worldwide-s16-384` only as a distilled fallback.
Construct MetaCLIP2 with `transformers.MetaClip2Model`, not generic `CLIPModel`.
Fallback is CLIP ViT-L/14.
MetaCLIP2 route is useful because errors may decorrelate from DINOv3.
Train MetaCLIP2 route as frozen feature plus linear probe first.
Do not block V1 or V2 on MetaCLIP2.
Package only if runtime, imports, and offline construction are safe.

## SigLIP2 Branch
Use SigLIP2-giant as a heterogeneous A/B branch after MetaCLIP2 or alongside it if rental compute is available.
SigLIP2 is not a replacement for the DINOv3 route; it is a decorrelated expert candidate for fusion.
Train frozen features plus a calibrated linear or attention-pooling head first, then test light PEFT only if the frozen branch has useful error decorrelation.
Fuse SigLIP2 only in evidence/logit space and recalibrate the fused logits.
Package only if runtime, imports, offline construction, and Brier/SN34 gates pass.

## PE / Perception Encoder Branch
PE or Perception Encoder is a Block F/F+ frozen-probe candidate for OOD generator robustness.
Treat PE as a heterogeneous backbone, not a replacement for the current DINOv3-L V1 path.
Train frozen features plus a calibrated linear head first.
Fuse with DINOv3 only in logit space after both individual routes pass calibration and runtime checks.
Do not ship PE in V1 unless the single DINOv3 package has already cleared Block D and E.

## Video Architecture
Video input is `[B, T, 3, H, W]` uint8 RGB.
Start with `T=16`.
Start resolution `224` or `256`.
Use image encoder per frame.
Aggregate frame features by mean for V1.
Add attention pooling for V1.5.
Add temporal transformer for V2.
Add motion consistency or frame-difference branch for V3.
Track temporal flicker artifacts.
Track identity consistency for face videos.
Use `gasstation/gs-videos-v3`.
Use semisynthetic video as synthetic label.
Do not start video until image pipeline is stable.

## Audio Architecture
Audio input is `[B, 96000]` float32 for 6 seconds at 16 kHz.
Audio range is `[-1, 1]`.
Audio is mono.
Start with spectrogram CNN.
Then test wav2vec2-like encoder.
Then test anti-spoofing architecture.
Track language and source diversity.
Do not mix sample rates incorrectly.
Output `[B, 2]` logits.
Calibrate final logits.
Do not start audio until image is credible and video has a baseline.

## Human Vertical Architecture
Human vertical supports image and video.
Human vertical does not support audio.
Use `--vertical human` only for image/video.
Train human image model with faces, people, body, face swap, person manipulation, and human-centric synthetic data.
Use `image_human_datasets.yaml`.
Train human video model with identity consistency, temporal face artifacts, body motion, and face manipulation.
Use `video_human_datasets.yaml`.
Track human vertical separately from general vertical.
Do not let human vertical distract from first general image success.

## Package Architecture
Package directory contains `model_config.yaml`.
Package directory contains `model.py`.
Package directory contains `model.safetensors` or named safetensors files.
Package may contain `config.json` if needed for local architecture construction.
Package does not contain datasets.
Package does not contain checkpoints with optimizer.
Package does not contain notebooks.
Package does not contain cache files.
Package does not contain unused branch weights.
Package is rendered from training artifacts.
Package is validated before zipping.
Package manifest is generated outside ZIP.
ZIP is hashed.
ZIP is archived.

## Sandbox Import Architecture
Import validation is a hard pre-zip gate.
Run the static analyzer before every ZIP.
No package can be zipped or pushed if static analysis fails.
Allowed imports include `torch`, `torch.nn`, `torch.nn.functional`, `torch.cuda.amp`, `torchvision`, `torchvision.models`, `torchvision.transforms`, and `torchaudio`.
Allowed ML imports include `transformers`, `timm`, `einops`, `safetensors`, `safetensors.torch`, and `flash_attn`.
Allowed image/video imports include `PIL`, `PIL.Image`, `cv2`, `skimage`, and `decord`.
Allowed scientific imports include `numpy`, `scipy`, `scipy.ndimage`, and `scipy.signal`.
Allowed utility imports include `fvcore`, `ultralytics`, `math`, `functools`, `typing`, `collections`, `dataclasses`, `enum`, `abc`, and `pathlib`.
Blocked imports include `os`, `sys`, `subprocess`, `shutil`, `socket`, `requests`, `urllib`, `http`, `asyncio`, `aiohttp`, `httpx`, `pickle`, `marshal`, `shelve`, `dill`, `cloudpickle`, `joblib`, `importlib`, `builtins`, `code`, `runpy`, `numba`, `cython`, `ctypes`, `cffi`, `mmap`, `signal`, `multiprocessing`, `concurrent`, `threading`, `apex`, `deepspeed`, `tensorboard`, `wandb`, `mlflow`, `boto3`, `google.cloud`, `azure`, `sqlite3`, `psycopg2`, `pymongo`, `redis`, `tempfile`, `glob`, `h5py`, `pty`, `tty`, and `termios`.
Blocked calls include `eval`, `exec`, `compile`, `__import__`, `getattr`, `setattr`, `globals`, and `locals`.
Static analyzer must reject blocked imports and calls.
Static analyzer must reject `peft` in submitted `model.py`.

## Offline Package Test
The package test loads `model.py` from package directory.
The package test points Hugging Face cache to an empty location.
The package test blocks or detects network attempts when possible.
The package test calls `load_model`.
The package test runs deterministic uint8 tensors.
The package test uses actual GASBench image dtype: uint8 `[B, 3, H, W]`.
The package test runs batch sizes `1`, `2`, `4`, and `8`.
The package test runs on CPU first.
The package test runs on GPU if available.
CPU and GPU logits should have matching predictions and bounded numeric drift.
The package test runs fp32 path when supported.
The package test runs bf16 path when supported.
The package test does not use fp16 for DINOv3 by default.
The package test checks output shape.
The package test checks dtype.
The package test checks no NaN.
The package test checks no Inf.
The package test checks deterministic logits.
The package test records load time.
The package test records forward latency.
The package test records GPU memory if available.
The package test fails on remote downloads.

## Logit Parity Test
The parity test loads training model.
The parity test loads rendered package model.
The parity test feeds identical tensors.
The parity test compares raw logits.
Use max absolute difference.
Use mean absolute difference.
Use prediction agreement.
Tolerance is `1e-4` for float32.
Tolerance is `5e-3` for bf16.
If LoRA is merged, compare unmerged training model to merged package model.
If the model is fully fine-tuned, compare the training model to the exported package model.
If calibration is embedded, compare calibrated logits.
No push without parity report.

## Registry Architecture
Data registry records ingestion events.
Model registry records trained models.
Benchmark registry records GASBench runs.
Package registry records package manifests.
Submission registry records push events.
Experiment registry records training runs.
Every run gets an ID.
Every package links to training and calibration IDs.
Every benchmark links to package ID.
Every submission links to package ID and network response.
Every submission records `slot_id` as `1`, `2`, or `3` when `submissions_max == 3`.
Every submission records `slot_role` as `champion`, `candidate`, or `rollback`.
Every submission records `previous_zip_path_for_rollback`.
Every report links to benchmark IDs.

## Monitoring Architecture
Use `gascli d perf` for own score.
Record run ID.
Record status.
Record modality.
Record vertical.
Record SN34 score.
Record MCC.
Record Brier.
Record timestamp.
Record score delta from previous model.
Use metagraph snapshots for registration context.
Use public leaderboard only if available and allowed.
Do not scrape aggressively.

## Drift Architecture
Track score by GAS-Station week.
Track score by generator model.
Track score by generator hotkey if available.
Track false-negative rate by generator family.
Flag a week if SN34 drops more than `0.03`.
Flag a generator if accuracy drops more than `5` percentage points.
Trigger targeted retraining on drift.
Keep replay buffer from older weeks.
Do not overfit newest week.

## Rollback Architecture
Keep previous deployed ZIP.
Keep previous package hash.
Keep previous model registry row.
Keep previous benchmark report.
If new push fails or scores worse, re-push previous package only if server behavior supports it.
If multiple slots are confirmed, reserve rollback slot.
If rollback is impossible, stop pushing until clearly better candidate exists.
Rollback command must require manual confirmation.

## Final Architecture Rule
Simple, validated, calibrated, offline, benchmarked, and pushed beats complex, unvalidated, uncalibrated, online-dependent, and unbenchmarked.

## Detailed Image Data Architecture
The image loader should support local files.
The image loader should support Hugging Face parquet metadata.
The image loader should support archive-extracted paths.
The image loader should support GAS-Station week directories.
The image loader should emit uint8 RGB tensors for model input.
The training transform may use PIL, OpenCV, Kornia, or Albumentations.
The submitted model should not depend on training transform libraries unless allowed and required.
The manifest builder should normalize labels to binary.
The manifest builder should preserve original media type.
The manifest builder should preserve generator metadata.
The manifest builder should preserve source dataset.
The manifest builder should preserve split.
The sampler should balance class.
The sampler should balance dataset.
The sampler should optionally balance generator family.
The sampler should optionally overweight semisynthetic hard cases.
The sampler should optionally overweight latest GAS-Station week for adaptation.
The sampler should never allow one huge dataset to dominate.

## Detailed Video Data Architecture
Video data should be indexed at video level.
Video manifest should include duration.
Video manifest should include fps if known.
Video manifest should include frame count if known.
Video manifest should include generator/source metadata.
Video training should sample clips.
Video validation should use deterministic frame selection.
Video V1 should use fixed number of frames.
Video V1 should avoid expensive optical flow.
Video V2 may add temporal transformer.
Video V3 may add frame-difference features.
Video packaging must respect `num_frames` in `model_config.yaml`.
Video runtime should be measured early because full benchmark timeout is per modality.

## Detailed Audio Data Architecture
Audio data should be indexed at clip level.
Audio manifest should include sample rate.
Audio manifest should include duration.
Audio manifest should include channel count.
Audio manifest should include language when available.
Audio manifest should include speaker/source when available.
Audio preprocessing should resample to 16 kHz.
Audio preprocessing should produce 6 second clips.
Audio validation should use deterministic crop/pad.
Audio V1 should use spectrogram CNN.
Audio V2 may use wav encoder.
Audio package must accept `[B, 96000]` float32.
Audio should not block image work.

## Training Architecture
Training runs are config-driven.
Training configs define manifest paths.
Training configs define model ID.
Training configs define resolution.
Training configs define sampler.
Training configs define augmentations.
Training configs define optimizer.
Training configs define scheduler.
Training configs define loss.
Training configs define validation splits.
Training configs define checkpoint policy.
Training configs define calibration policy.
Training configs define output directories.
Training should set deterministic seeds.
Training should log all hyperparameters.
Training should save best checkpoint by SN34.
Training should save best checkpoint by Brier as secondary.
Training should save last checkpoint.
Training should log failures.
Training should write model card draft.

## Optimizer Architecture
Use AdamW for first models.
Use different learning rates for head and backbone or adapters.
Use head LR around `1e-4`.
Use backbone/adapter LR around `1e-5` to `5e-5` depending on mode.
Use weight decay around `0.02`.
Use warmup around 5 percent of steps or one epoch.
Use cosine schedule first.
Use gradient clipping.
Use mixed precision where stable.
Use accumulation when batch size is small.
Do not tune optimizer endlessly before data and package pipeline are working.

## Augmentation Architecture
Augmentations must be realistic.
Augmentations must not erase authenticity signal.
Clean validation must remain clean.
Distorted validation must be separate.
Training can mix clean and distorted samples.
Expert A should use moderate distortions.
Expert B should use stronger distortions.
Distortion policy should be logged.
Distortion seed should be logged when reproducibility matters.
Do not compare models without recording augmentation policy.

## Benchmark Architecture
The benchmark runner should support debug.
The benchmark runner should support small.
The benchmark runner should support full.
The benchmark runner should support gasstation-only.
The benchmark runner should support latest GAS-Station download.
The benchmark runner should support cache directory.
The benchmark runner should support result directory.
The benchmark runner should support run name.
The benchmark runner should capture stdout.
The benchmark runner should capture stderr.
The benchmark runner should capture exit code.
The benchmark runner should record start and finish time.
The benchmark parser should read result JSON.
The benchmark parser should read records parquet.
The benchmark parser should produce summary markdown.
The benchmark parser should produce failure CSV.
The benchmark parser should update registry.

## Package Manifest Architecture
The package manifest should be JSON.
The package manifest should be written outside ZIP.
The package manifest should include `package_id`.
The package manifest should include `model_id`.
The package manifest should include `modality`.
The package manifest should include `vertical`.
The package manifest should include `package_path`.
The package manifest should include `package_sha256`.
The package manifest should include `zip_size_bytes`.
The package manifest should include `uncompressed_size_bytes`.
The package manifest should include `model_py_sha256`.
The package manifest should include `model_config_sha256`.
The package manifest should include `weights_sha256`.
The package manifest should include `checkpoint_id`.
The package manifest should include `calibration_id`.
The package manifest should include `training_run_id`.
The package manifest should include `validation_report`.
The package manifest should include `debug_benchmark_id`.
The package manifest should include `small_benchmark_id`.
The package manifest should include `full_benchmark_id`.
The package manifest should include `gasstation_benchmark_id`.
The package manifest should include `import_validation_status`.
The package manifest should include `offline_test_status`.
The package manifest should include `logit_parity_status`.
`logit_parity_status` should include `max_abs_diff`.
`logit_parity_status` should include `mean_abs_diff`.
`logit_parity_status` should include `prediction_agreement`.
`logit_parity_status` should include `dtype`.
`logit_parity_status` should include `tolerance`.
`logit_parity_status` should include `status`.

## Preflight Architecture
Preflight loads environment.
Preflight checks package directory.
Preflight checks required files.
Preflight validates model config.
Preflight validates imports.
Preflight runs offline package test.
Preflight runs logit parity when applicable.
Preflight runs GASBench debug.
Preflight optionally runs GASBench small.
Preflight computes hashes.
Preflight writes package manifest.
Preflight prints push command.
Preflight does not push by default.
Preflight requires explicit `--push` if push automation is ever added.
Manual approval remains required for mainnet push.

## Mainnet Operations Architecture
Submission runbook validates wallet.
Submission runbook validates hotkey.
Submission runbook validates registration.
Submission runbook validates package hash.
Submission runbook validates benchmark gates.
Submission runbook validates vertical.
Submission runbook validates no wrong modality.
Submission runbook runs `gascli d push`.
Submission runbook must not re-implement presigned-URL handling.
Submission runbook must not re-implement R2 upload, hash verification, blockchain registration retries, or Epistula signing.
Submission runbook must not re-implement Epistula authentication.
Wallet hotkey remains the credential and `gascli` signs requests.
Package creation should be a standard ZIP of `model_config.yaml`, `model.py`, and `*.safetensors`.
Inspect `bitmind-subnet/gas/utils/model_zips.py` only if upload returns a structural ZIP error.
Submission runbook records response.
Submission runbook records submission counts.
Submission runbook records metadata.
Submission runbook starts performance polling.
Submission runbook archives output.

## Failure Handling Architecture
If package import fails, fix `model.py`.
If offline package test fails, remove remote/cache dependency.
If logit parity fails, fix export or normalization.
If debug fails, fix package contract.
If small fails for accuracy, improve model or data.
If small times out, reduce runtime.
If full fails, inspect per-dataset failures.
If Brier fails, calibrate or adjust loss.
If semisynthetic fails, add semisynthetic hard cases.
If real false positives fail, add real diversity and recalibrate.
If GAS-Station-only fails, refresh data and target recent generator families.
If push fails, save exact error and do not retry blindly.
If network score is worse, evaluate rollback possibility.

## Economics Architecture
Every expensive training run should have expected value.
Every rented GPU run should have a goal.
Every run should have stop criteria.
Every model should be compared to champion.
Every push should have a reason.
Winner-take-all means marginal weak models are low value.
Small local improvements may not justify mainnet push.
Large SN34 improvement justifies push.
Runtime improvement may justify push if score is similar and reliability improves.
Calibration improvement may justify push if MCC is stable.
Do not chase leaderboard without maintaining reproducibility.

## Module Specification: `read_gasbench_configs.py`
Input is GASBench config path.
Output is normalized dataset table.
Parse image configs.
Parse video configs.
Parse audio configs.
Parse human image configs.
Parse human video configs.
Extract dataset name.
Extract dataset path.
Extract media type.
Extract modality.
Extract notes.
Extract benchmark size when available.
Extract sampling limits when available.
Write JSON summary.
Write parquet table.
Fail if config path is missing.
Fail if required fields are missing.

## Module Specification: `build_manifest.py`
Input is dataset audit table.
Input is normalized dataset config table.
Input is data root.
Output is immutable manifest parquet.
Support local file datasets.
Support Hugging Face datasets.
Support parquet datasets.
Support archive datasets after extraction.
Support GAS-Station week partitions.
Normalize labels.
Map real to `0`.
Map synthetic to `1`.
Map semisynthetic to `1`.
Preserve original label.
Preserve original media type.
Preserve dataset source.
Preserve generator metadata.
Write manifest hash.
Write manifest summary.
Fail on unknown labels unless explicitly mapped.

## Module Specification: `dedupe_images.py`
Compute exact file hash.
Compute pHash.
Compute dHash if useful.
Compute aHash if useful.
Group exact duplicates.
Group near duplicates.
Mark duplicate group ID.
Prevent train-validation leakage.
Do not delete raw files by default.
Write dedupe report.
Write leakage report.
Allow manual review of near-duplicate thresholds.

## Module Specification: `sample_balanced.py`
Input is manifest.
Input is target class mix.
Input is dataset caps.
Input is semisynthetic weight.
Input is GAS-Station week weight.
Output is sampled manifest.
Balance real and synthetic labels.
Balance datasets.
Balance generator families when available.
Optionally oversample semisynthetic.
Optionally oversample recent GAS-Station.
Optionally include replay buffer.
Write sample distribution report.
Fail if one dataset exceeds maximum allowed dominance.

## Module Specification: `provenance_extractor.py`
Extract C2PA metadata where available.
Use `c2pa-python` for offline C2PA extraction when available in the local environment.
Do not import `c2pa-python` from submitted `model.py`.
Extract generator metadata where available.
Extract content credentials status where available.
Store provenance in manifest fields.
Store provenance output as parquet manifest columns only.
Never make provenance required at inference.
Never build package logic that fails when metadata is absent.
Use provenance for weak labels and analysis.
Use provenance for stratified validation.
Write provenance coverage report.

## Module Specification: `dinov3_binary.py`
Construct DINOv3 backbone offline where package requires it.
Support frozen mode.
Support partial fine-tune mode.
Support head-only mode.
Support CLS pooling.
Support mean patch pooling.
Support register token pooling.
Support token-ranked pooling.
Output raw binary logits.
Expose training-time model class.
Expose package-compatible model class.
Keep submitted path simple.

## Module Specification: `inspect_backbone_config.py`
Load processor in training environment with `AutoImageProcessor.from_pretrained(model_id)`.
Extract `image_mean`.
Extract `image_std`.
Extract `crop_size`.
Print mean.
Print std.
Print crop settings.
Print resize settings.
Print patch size.
Print hidden size.
Print number of layers.
Print number of attention heads.
Print register token information if available.
Write JSON artifact.
This artifact becomes package input.
Package must not need remote processor lookup.
Hard-code resolved preprocessing values into submitted `model.py`.
Do not assume ImageNet stats.
Do not assume all LVD-1689M checkpoints use identical preprocessing.

## Module Specification: `token_ranker.py`
Accept hidden states.
Separate CLS token.
Separate register tokens.
Separate patch tokens.
Compute patch score.
Support L2 score.
Support distance-from-mean score.
Support learned attention score.
Support top-percent selection.
Support top-k selection.
Return pooled selected token representation.
Return optional debug statistics.
Be deterministic in eval mode.
Be cheap enough for inference.

## Module Specification: `calibrator.py`
Implement temperature parameter.
Implement optional two-class bias.
Keep temperature positive.
Support fitting on validation logits.
Support NLL objective.
Support Brier reporting.
Support SN34 reporting.
Save parameters.
Load parameters in package.
Apply calibration to logits.
Do not convert logits to probabilities in returned output.

## Module Specification: `losses.py`
Implement cross entropy.
Implement Brier loss.
Implement focal loss.
Implement focal plus Brier.
Implement optional retention loss.
Implement optional distillation loss.
Return component dictionary.
Log CE separately.
Log Brier separately.
Log focal separately.
Log retention separately.
Do not hide loss tradeoffs.

## Module Specification: `train_image.py`
Load config.
Load manifest.
Build sampler.
Build transforms.
Build model.
Build optimizer.
Build scheduler.
Train epochs.
Validate periodically.
Save best by SN34.
Save best by Brier.
Save last.
Write experiment registry row.
Write model card draft.
Support resume.
Support small smoke training.
Support full training.

## Module Specification: `validate.py`
Evaluate model.
Support multiple validation splits.
Compute logits.
Compute probabilities for metrics only.
Compute MCC.
Compute Brier.
Compute SN34.
Compute per-dataset metrics.
Compute per-generator metrics.
Compute per-media metrics.
Compute semisynthetic metrics.
Compute calibration curves.
Write validation report.
Write failure cases.

## Module Specification: `hard_negative_mining.py`
Read validation failure report.
Find overconfident false positives.
Find overconfident false negatives.
Find semisynthetic misses.
Find GAS-Station misses.
Find generator-family misses.
Create hard-negative manifest.
Create targeted data request.
Do not add all failures blindly.
Balance hard negatives with broad data.

## Module Specification: `leave_one_generator_out.py`
Group synthetic samples by generator.
Create held-out generator splits.
Train or validate with generator held out.
Report score by held-out generator.
Report worst held-out generator.
Report average held-out generator.
Flag private-holdout risk.
Use this before major push.

## Module Specification: `transformation_gap.py`
Create clean validation.
Apply Level 1 transformations.
Apply Level 2 transformations.
Apply Level 3 transformations.
Apply Level 4 transformations.
Compute clean metrics.
Compute transformed metrics.
Compute worst-case gap.
Compute Brier gap.
Compute SN34 gap.
Flag robustness risk.

## Module Specification: `drift_monitor.py`
Read GAS-Station week manifests.
Read benchmark outputs by week.
Compute score by week.
Compute score delta week over week.
Compute generator-family drift.
Compute false-negative drift.
Flag >5 percentage point accuracy drop.
Flag >0.03 SN34 drop.
Run daily during weekly GAS-Station refresh windows.
Run weekly outside refresh windows.
Write drift report.
Trigger targeted training recommendation.

## Module Specification: `competitor_monitor.py`
Read public leaderboard only if available and allowed.
Read own `gascli d perf`.
Read metagraph context if useful.
Record visible top score.
Record own score.
Record score gap.
Record rank if visible.
Record timestamp.
Do not scrape aggressively.
Do not depend on unofficial data for correctness.

## Module Specification: `threshold_tracker.py`
Track visible score threshold if exposed.
Track score history.
Estimate whether marginal push is worth it.
Model the practical decay window as about 140 epochs, approximately one week.
Prefer push windows where the threshold is near `S + epsilon`.
Avoid marginal pushes immediately after a leader bump when threshold is closer to `S + boost`.
Do not delay clearly superior model.
Do not push weak model just because timing looks good.
Write push timing note.

## Module Specification: `gpu_health.py`
Poll GPU memory.
Poll GPU utilization.
Poll GPU temperature.
Poll power draw.
Record training step.
Record examples per second.
Write CSV.
Warn on overheating.
Warn on underutilization.
Help decide batch size and rental cost.

## Advanced Architecture: Knowledge Retention
Maintain frozen teacher.
Compare adapted features to teacher features.
Use cosine or MSE retention loss.
Start frozen-teacher cosine coefficient at `lambda_retention ~= 0.05`.
Use broad real images for retention.
Use a fixed `5000` sample slice of `nlphuji/flickr30k` as the first retention probe.
Keep the retention probe strictly out of training.
Record sha256 list for the retention probe.
Track upstream proxy accuracy if feasible.
Use small coefficient.
Disable if SN34 worsens.
This protects private-holdout generalization.

## Advanced Architecture: Orthogonal Feature Track
Extract frozen DINOv3 features.
Compute PCA or SVD subspace.
Separate semantic principal subspace.
Separate residual forgery-sensitive subspace.
Freeze semantic subspace.
Train classifier on residual features.
Compare against LoRA.
Use only as research if LoRA overfits.

## Advanced Architecture: Distillation
Teacher is best ensemble.
Student is ConvNeXt, small ViT, ShuffleNet, or MobileNet-style detector.
Distill logits.
Optionally distill features.
Train on broad plus hard cases.
Benchmark runtime.
Use as second slot only if slots confirmed.
Use as replacement only if SN34/runtime tradeoff is better.

## Advanced Architecture: Fusion Optimization
Start with grid search.
Then use Bayesian optimization if needed.
NSGA-II is optional later.
Optimize SN34.
Penalize runtime.
Constrain Brier.
Constrain semisynthetic recall.
Avoid overfitting fusion to one split.
Validate across generator holdouts.

## Advanced Architecture: Self-Generation
Do not build in month 1.
Use only for uncovered failure modes.
Record prompts.
Record generator model.
Record generator version.
Record seed when available.
Keep generated data out of final validation.
Do not spend API budget until public and GAS data are exploited.

## Controlled TTA Architecture
TTA is implemented as an optional inference wrapper.
The default package path has TTA disabled.
The TTA wrapper receives uint8 tensor.
The TTA wrapper creates deterministic views.
View 1 is standard resize path.
View 2 is center-crop or mild rescale path.
View 3 is optional and only used if runtime permits.
Each view uses the same normalization.
Each view passes through the same model.
Logits are averaged in logit space.
The wrapper returns raw logits.
The wrapper never returns probabilities.
The wrapper records no state.
The wrapper uses no randomness in eval.
Benchmark TTA against no-TTA.
Enable TTA only after the no-TTA package passes `gasbench --small` with at least `25` percent runtime margin.

## Sandbox Edge-Case Architecture
The package model should infer device from input.
The package model should avoid `.cuda()` inside `forward`.
The package model should avoid `torch.device("cuda")` assumptions.
The package model should avoid optional dependency imports.
The package model should not run DINOv3 forward in fp16 by default.
The package model should prefer bf16 for reduced precision DINOv3 inference.
The package model should fall back to fp32 when bf16 is unavailable or unstable.
Offline package tests must assert no NaN and no Inf for fp32 and bf16 paths when both are supported.
The package model should not import `flash_attn` unless availability is confirmed.
The package model should handle batch size 1.
The package model should handle non-contiguous tensors by calling safe tensor operations.
The package model should avoid Python-side loops over batch if possible.
The package model should keep tensor shapes explicit.
The package model should fail during local test if an unsupported shape appears.

## Data Streaming Architecture
`download_hf.py` supports streaming mode.
Streaming mode inspects dataset schema.
Streaming mode samples a small subset.
Streaming mode estimates label distribution.
Streaming mode writes a small manifest.
Snapshot mode downloads immutable local data.
Snapshot mode is used for serious reproducible training.
Snapshot mode is required for final candidate training.
Streaming mode is forbidden for runs whose checkpoint will be benchmarked for push or pushed.
Both modes record dataset revision.
Both modes record access date.
Both modes record sample caps.
The manifest should mark `source_access_mode` as `streaming` or `snapshot`.

## Cost Tracker Architecture
Create `src/sn34disc/monitoring/cost_tracker.py`.
Input is experiment registry.
Input is GPU provider.
Input is GPU type.
Input is hourly price.
Input is start and stop time.
Output is cost report.
Compute GPU hours.
Compute total cost.
Compute cost per candidate.
Compute cost per pushed model.
Compute cost per SN34 improvement if network score exists.
Use cost report during rental decisions.

## Weekly Report Architecture
Create `src/sn34disc/monitoring/weekly_report.py`.
Read model registry.
Read benchmark registry.
Read submission registry.
Read drift report.
Read cost report.
Read latest `gascli d perf` output.
Compare deployed champion to candidate.
Compare this week to previous week.
Flag score regression greater than `0.02`.
Flag score regression greater than `0.03` for rollback review.
Flag Brier regression.
Flag semisynthetic regression.
Flag runtime regression.
Write markdown report.

## Video Frame Sampler Architecture
Create `src/sn34disc/data/video_sampler.py`.
Support first-N frames.
Support uniform frames.
Support simple keyframes by frame difference.
Support deterministic validation sampling.
Support random training sampling.
Record sampler type in manifest.
Record sampler type in training config.
Benchmark sampler runtime.
Compare video metrics by sampler.

## Audio Preprocessing Architecture
Create `src/sn34disc/data/audio_preprocess.py`.
Inspect source sample rate.
Resample to target sample rate.
Convert to mono.
Crop or pad to duration.
Record original duration.
Record original sample rate.
Record resampling method.
Use deterministic validation crop.
Use random training crop only if useful.

## Reward And Format Verification Architecture
Create `src/sn34disc/verification/current_contract.py`.
Read local Safetensors docs.
Read local discriminator docs.
Read local incentive docs.
Read GASBench constants.
Read GASBench inference utility.
Read GASBench metrics utility.
Emit current format decision.
Emit current output-class decision.
Emit current scoring decision.
Emit current timeouts.
Emit current allowed imports.
Emit whether image, video, and audio reward pools are independent.
Emit whether `vertical=human` and `vertical=general` are separate pools.
Emit selected competitor-monitoring scope as modality plus vertical.
Fail if docs and code disagree on critical contract.
Require manual resolution if critical contract changes.
