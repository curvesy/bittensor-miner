# BitMind SN34 Remaining Execution Plan

Date: 2026-04-28

This is the current execution source of truth from this point forward.

Use this file for order and gates.

Use `docs/plan_final.md` for long-term policy.

Use `docs/architecture_final.md` for architecture details.

Use `docs/how_todos.md` for older implementation detail when this file references an existing module.

Use `docs/pleasereadthis.md` and `docs/what_till_now.md` as historical resumes.

Treat `docs/plan_1.md` as an audit/inspiration log only. It contains useful warnings, but it also contains stale claims that are now wrong because later work already added real DINO paths, current-contract verification, bf16/offline tests, strict pHash leakage checks, DINOv3-B/L training, calibration, and failure-bucket reports.

## 0. Current State

Current working project:

- `sn34_discriminator/`

Current best local baseline:

- DINOv3-L frozen probe
- backbone: `facebook/dinov3-vitl16-pretrain-lvd1689m`
- validation SN34: `0.817339`
- validation Brier: `0.042028`
- validation MCC: `0.883374`
- validation ECE: `0.017140`
- validation real FPR: `0.038667`
- validation synthetic FNR: `0.078667`
- validation semisynthetic FNR: `0.250000`

Current locked local C.2 comparison path:

- Active split: `sn34_discriminator/artifacts/manifests/block_b2_candidate_image_splits_size_safe.parquet`
- Evaluation preprocessing: `288 + squish`
- Per-resolution calibration: required
- Best frozen reference on this locked path: SN34 `0.783086`, Brier `0.050609`, ECE `0.011006`, MCC `0.868093`
- Current best local C.2 candidate: DINOv3-L, `tuning_mode=layernorm`, `head_mode=mil_topk`, `loss=forensic`, `focal_gamma=2.0`, `augmentation=off`, `sampler=hard_bucket`, `dcpt_level=l2`, `dcpt_kl_weight=0.25`, `eval=288+squish`
- Current best local C.2 SN34: `0.887507`
- Current best local C.2 Brier: `0.025732`
- Current best local C.2 MCC: `0.929341`
- Current best local C.2 ECE: `0.011378`
- Current best local C.2 real FPR: `0.033333`
- Current best local C.2 synthetic FNR: `0.037333`
- Current best local C.2 semisynthetic FNR: `0.046512`
- Current best local C.2 report: `sn34_discriminator/runs/experiments/c2_dcpt_l2_layernorm_mil_topk_forensic_g20_hardbucket_eval288_squish/train_report.json`
- Current best local C.2 trainable parameters: `108,549` / `303,137,797` (`0.0358%`)
- Current C.2.11 calibration gate: passed for the DCPT L2 LayerNorm candidate. Temperature `0.726509`, bias `[+0.049239, -0.049239]`, validation SN34 `0.887507`, Brier `0.025732`, ECE `0.011378`.
- Current C.2.11 diagnostics: `sn34_discriminator/artifacts/reports/c2_11_calibration_dcpt_l2_layernorm_mil_topk_288_squish.json`
- Current Block D package: `sn34_discriminator/packages/image_detector_dinov3_l_mil_topk_ln_dcpt_288/`
- Current Block D zip: `sn34_discriminator/artifacts/packages/image_detector_dinov3_l_mil_topk_ln_dcpt_288.zip`
- Current Block D zip size: `1,126,658,176` bytes, below the `5GB` gate.
- Hard-bucket plus LayerNorm fixed the previous semisynthetic-FNR weakness on the locked validation split.
- DCPT L2 improved locked SN34 and the distorted/GAS-old weaknesses, but document robustness is now the main warning slice.
- A document replay repair was attempted and rejected because it worsened documents, static, distorted, Brier, real FPR, and semisynthetic FNR.

Correct scoring rule:

- SN34 is not a linear weighted sum.
- Use the GASBench formula: `sn34_score = sqrt(MCC_norm * Brier_norm)`.
- `MCC_norm = clamp((MCC + 1) / 2, 0, 1) ** 1.2`.
- `Brier_norm = max(0, (0.25 - Brier) / 0.25) ** 1.8`.
- Because the Brier exponent is `1.8`, calibration is a first-class optimization target, not a cosmetic post-process.

Current Block B/B.2 data:

- B.2 raw cache manifest: `33,192` rows
- B.2 strict deduped manifest: `31,261` rows
- B.2 size-safe strict manifest: `31,254` rows
- real: `14,498`
- synthetic: `15,658`
- semisynthetic: `1,098`
- synthetic generator families: `43`
- GAS-Station weeks populated: `2`
- GAS-Station weeks present: `2026W15`, `2026W17`
- GAS-Station `2026W18` directory may exist but had `0` indexed files at the last B.2 rebuild
- candidate split: `10,000` rows
- train: `3,500` real and `3,500` positive
- validation: `750` real and `750` positive
- calibration: `750` real and `750` positive
- cross-split SHA256 leakage: `0`
- cross-split pHash leakage: `0`

Current important artifacts:

- Historical Block B manifest: `sn34_discriminator/artifacts/manifests/block_b_cached_images_manifest_strict_deduped.parquet`
- Deprecated Block B split, reproduction only: `sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits.parquet`
- `sn34_discriminator/artifacts/manifests/block_b2_cached_images_manifest_strict_deduped_size_safe.parquet`
- Active default C.2 split: `sn34_discriminator/artifacts/manifests/block_b2_candidate_image_splits_size_safe.parquet`
- `sn34_discriminator/artifacts/manifests/b2_validation_slices/`
- `sn34_discriminator/runs/experiments/frozen_probe_dinov3_b_block_b_candidate/`
- `sn34_discriminator/runs/experiments/frozen_probe_dinov3_l_block_b_candidate/`
- `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_l_block_b_candidate_failure_buckets.json`

Current validator/GASBench package constants:

- Image batch size default: `32` (`gasbench/src/gasbench/config.py`).
- Full image benchmark size: `55,000` images (`gasbench/src/gasbench/dataset/configs/image_datasets.yaml`).
- Entrance exam timeout: `5,100` seconds.
- Full benchmark timeout: `18,000` seconds per modality.
- Image package input: uint8 NCHW tensors.
- Image package output: raw logits `[B,2]`; never return softmax probabilities.
- `model_config.yaml.dtype` can select `float32`, `float16/fp16`, or `bfloat16/bf16`.
- GASBench casts model outputs to fp32 before scoring.
- Evaluator is single-model/single-process inference; do not assume DDP/FSDP/tensor-parallel inside the evaluator.
- Rental H100/A6000/A100 improves training throughput and branch exploration, but it does not change submitted package inference, ZIP size, batch-32, timeout, determinism, or calibration gates.

## 0.5 Verified 2026 References And Caveats

These references guide the next local candidate path. They are not automatic truth for BitMind scoring; every borrowed recipe is re-gated by calibrated SN34.

- NTIRE 2026 robust AI-generated image detection: `arXiv:2604.11487`. The public challenge emphasizes transformed in-the-wild images, broad generator coverage, and high-resolution DINOv3-style systems. It optimizes ROC AUC, not SN34.
- LOGER: `arXiv:2604.03558`. Uses local/global routes, multi-resolution vision foundation models, MIL top-k patch aggregation, dual-level supervision, and logit-space fusion.
- NTIRE 2026 Robust Deepfake Detection report: `arXiv:2604.24163`. Confirms degradation training, foundation-model scaling, DINOv3-family solutions, dynamic/high-resolution training ideas, deep supervision, and SCL/drop-path style auxiliaries in top methods. Treat these as Block F or late C.2 candidate ideas, not as automatic local defaults.
- HEDGE: `arXiv:2604.03555`. Uses heterogeneous routes: staged DINOv3, higher-resolution branch, MetaCLIP2 branch, logit-space fusion, and gating. Keep the idea, but do not build an ensemble before a single package is stable.
- LPT: `arXiv:2604.12307`. Uses LoRA-based pairwise training with clean/distorted views and CE+KL+MSE-style consistency. This is the preferred Block F training loss direction because it is robustness-oriented without deliberately sharpening logits like focal loss.
- PPL / Panoptic Patch Learning: `arXiv:2504.01396`, ICLR 2026. Addresses few-patch bias in AIGI detectors with Random Patch Replacement and patch-wise contrastive learning. This is a Block F training-time addition because it directly matches our patch-token heads and adds no package inference cost.
- BEMA: keep as a Block F checkpoint-selection candidate alongside raw, EMA, and SWA. It is not a package architecture change; select by calibrated SN34 and Brier.
- Logit-shift calibration: `arXiv:2602.01973`. Fits a small scalar correction on target-style samples while keeping the detector frozen. The paper reports accuracy gains, not guaranteed Brier gains; treat it as high-EV and gate it locally by Brier, calibrated SN34, and slice regressions.
- GenD: `arXiv:2508.06248`. LayerNorm-only adaptation with L2-normalized features is a cheap local branch. Caveat: its strongest setting relies on paired real/fake structure; BitMind data is mostly unpaired across generators, so treat it as an experiment, not a guaranteed lift.
- Effort: `arXiv:2411.15633`, ICML 2025. Orthogonal/SVD subspace adaptation is real and promising, but more complex than GenD; defer until the simpler C.2 path has a package-worthy candidate.
- DINOv3 cross-generator token ranking: `arXiv:2511.22471`. Patch tokens carry important authenticity signal; do not rely only on CLS/register summary tokens.
- ScaleDF/scaling-law evidence supports data-centric diversity: generator-family and real-domain diversity matter more than raw image count alone. Keep family-diverse sampling and replay when adding new GAS weeks.

Important framing rule:

- NTIRE-style methods often optimize ROC AUC. BitMind SN34 is `sqrt(MCC_norm^1.2 * Brier_norm^1.8)`, so calibration can dominate. A method that improves AUC but worsens Brier or ECE can lose SN34 and must be rejected.
- High resolution is allowed by GASBench package config, but it must pass batched inference, calibration, and package parity gates. A rented H100/B200 for training does not remove validator/package inference constraints.
- Renting H100/A6000/A100 improves training throughput and VRAM, not the submitted package contract. The first rental GPU candidate remains DINOv3-L; after F.2 code readiness and one DINOv3-L run, measure three aggressive Block F lanes if rental compute is available: DINOv3-H+@512, DINOv3-7B, and heterogeneous MetaCLIP2/SigLIP2 two-expert fusion.
- DINOv3-H+ at `512` is the preferred high-resolution scale candidate for Block F because it keeps package size and benchmark runtime realistic while exposing many more patch tokens than `288`.
- A DINOv3-7B route is allowed by the SN34 package contract if it loads offline, emits raw logits, passes parity, and finishes GASBench. Treat it as a serious measured rental branch, not a debate item. It can replace H+ only if it beats H+ by measured SN34/Brier and passes ZIP/runtime gates.
- Heterogeneous two-expert fusion remains a primary SN34/Brier branch, not a fallback. Use the best DINO route plus MetaCLIP2 or SigLIP2, fuse evidence (`logit_fake - logit_real`) with learned calibration weights, and recalibrate the fused logits.
- Do not make `1100` or arbitrary non-multiple-of-16 resolutions package defaults. If very high resolution is tested, use deterministic multiples of 16 such as `1024` or `1152`, and keep them research-only unless runtime, calibration, and package parity pass.
- Current public BitMind leaderboard pressure is around `90%+` aggregate score with Brier near `0.021` on recent visible submissions. Treat this as motivation for Block F, not as a directly comparable local SN34 target because validator data is private and evolving.

## 1. Current Truth

Do not push mainnet now.

Do not treat local validation SN34 as validator/private-holdout truth.

Do not rent serious GPU yet.

Do not start DINOv3 full fine-tune yet.

Do not build ONNX paths.

Do not reimplement `gascli d push`.

Do not add `peft` to submitted package code.

Do not assume the packaged model uses the exact same preprocessing as training until parity proves it.

Do not assume the calibrator is active in package inference until package parity proves it.

Do not use the non-strict Block B split that had pHash leakage.

Use only strict leakage-free candidate splits for model comparison.

## 2. Document Order

Follow documents in this order:

1. `docs/plan_remaining.md`
2. `docs/pleasereadthis.md`
3. `docs/what_till_now.md`
4. `docs/architecture_final.md`
5. `docs/how_todos.md`
6. `docs/todos_final.md`
7. `docs/plan_final.md`
8. `docs/plan_1.md` only as audit/inspiration
9. `docs/plan_v2_complite.md` only as research archive

When files disagree:

- `docs/plan_remaining.md` wins for current execution.
- Local `bitmind-subnet` and `gasbench` repos win over all docs for contract.
- Current artifact reports win over old pasted audit text.
- `plan_1.md` warnings must be re-verified before implementation because several are stale.
- Do not copy scoring formulas from audit text unless they match GASBench code.

## 3. Block Status

Block A: Plumbing, contract, package safety.

- Status: about 95 percent complete.
- Done: contract verification, scaffold, smoke package, package validators, bf16/fp32 tests, network-blocked offline tests, real DINO package proof path, DINOv3-B proof package.
- Remaining: train-to-package preprocessing parity, candidate calibrator embedding, LoRA merge parity later.

Block B: Candidate data and splits.

- Status: complete for first real candidate baseline.
- Done: broad cache, strict dedupe, pHash leakage fix, coverage gate pass, balanced candidate split, size-safe manifest, active size-safe split default, validation slices.
- Remaining: bigger rental-grade v2 data, more GAS weeks if available, dataset-audit cleanup, DVC/manifest tracking discipline.

Block C: Local research and training.

- Status: started.
- Done: DINOv3-B frozen probe, DINOv3-L frozen probe, calibration, failure buckets, forensic loss wiring, augmentation module/smoke, family-diverse hard-bucket sampler, patch-aware head modes, resolution/resize sweep, locked `288+squish` local eval path, and local head/sampler ablations.
- Done now: C.2.5 GenD/LayerNorm-only A/B, C.2.9 multi-slice validation, C.2.10 held-out-family evaluation, C.2.2c DCPT L2, document replay rejection, and C.2.11 calibration diagnostics.
- Remaining immediate: none inside C.2 unless Block E exposes a failure.
- Remaining after Block D: Block E GASBench debug/small/GAS-Station/full gates, then B.2.9/F.1 and user-approved Block F if the package is safe.

Block D: Package real candidate.

- Status: first pass complete.
- Done: export current winner, embed calibrator in package forward path, prove static import safety, prove offline preflight, prove fp32/bf16 train-package parity on a balanced sample, run batch-32 fp32 smoke, ZIP, and manifest/report.
- Remaining: optional batch-32 bf16 preflight on GPU/rental if needed; then Block E GASBench.

Block E: GASBench candidate benchmarks.

- Status: B.2.9 balanced package passed a new E.2 small benchmark.
- Done: E.1 debug package/runtime pass on `image_20260430_211533` (original C.2 package).
- Done: E.2 small (original C.2, `image_20260430_213008`): SN34 `0.7064`, Brier `0.0691` — Brier gate failed.
- Done: B.2.9 data widening + balanced repair training (3 epochs, GAS=26%, LayerNorm DINOv3-L).
- Done: E.2 small (balanced B.2.9, `image_20260501_152418`): SN34 `0.8450`, Brier `0.0360`, accuracy `95.3%`, MCC `0.907` — new champion.
- Current champion package: `image_detector_dinov3_l_mil_topk_ln_b29_balanced`.
- Done: F.1 logit-shift alpha on the balanced B.2.9 package. `calibrator_alpha=0.4462` improved E.2 small to SN34 `0.8723`, Brier `0.0296`, accuracy `96.2%`, MCC `0.924`.
- Remaining before rental decision: optional B.2.9.1 targeted data repair for FakeClue-doc, FakeClue-FFPP, receipts-i2i, Nano-Banana, and fresh GAS; then user decides Block F rental.

Block F: Rented GPU serious training.

- Status: not started.
- Remaining: only after user explicitly approves Block F spending based on E.2 report.

Block G: Testnet week.

- Status: not started.
- Remaining: one week prod-style testnet loop.

Block H: Mainnet decision.

- Status: not ready.
- Remaining: only after testnet stability and push/rollback gates.

Block I: Weekly continual loop.

- Status: future operations.
- Remaining: refresh, replay, drift, hard-negative mining, candidate rotation.

## 4. Block A.1: Finish Local Safety Before More Training

Goal:

Close the local silent-failure gaps that can make a good validation score useless in package/GASBench.

### A.1.1 Train-To-Package Preprocessing Parity

Problem:

Training currently uses the Transformers image processor path.

The submitted package path may use uint8 tensors, internal resize, normalization, and bundled weights.

If these paths differ, calibration and validation scores can be wrong at inference.

Task:

- Add `sn34_discriminator/src/sn34disc/packaging/validate_train_package_parity.py`.
- Use a fixed set of 32 images from the candidate manifest.
- Run images through the training model path.
- Run the same images through the exported package `model.py`.
- Compare logits.
- Compare predictions.
- Report max absolute difference, mean absolute difference, prediction agreement, dtype, package path, model run path.

Acceptance:

- fp32 max absolute difference <= `1e-3`.
- bf16 max absolute difference <= `5e-3`.
- prediction agreement = `1.0`.
- bf16 is required for DINO candidates, not optional.
- Report written under `sn34_discriminator/artifacts/reports/`.

### A.1.2 Calibrator Package Embedding

Problem:

The DINOv3-L candidate is calibrated in a separate safetensors file.

If packaging ignores the calibrator, pushed inference is uncalibrated.

Task:

- Extend DINO package export to include calibration.
- Prefer folding temperature and bias into the final linear head.
- Current project calibrator convention is `z_cal = z / T + bias_calib`.
- Fold with `W_new = W / T`.
- Fold with `b_new = b / T + bias_calib`.
- Legacy/pre-scale convention `(z + bias_calib) / T` is supported only when explicitly requested.
- After folding, the package returns calibrated logits without a separate calibrator import.
- If folding is not possible for a future architecture, include `calibrator.safetensors` and load it inside package model.
- Ensure submitted package imports only allowed libraries.

Acceptance:

- Package logits equal calibrated training logits within tolerance.
- Post-fold train-package parity passes again.
- Package manifest records `calibrator_embedded: true`.
- Package manifest records calibrator source path and sha256.
- Package manifest records `calibrator_mode: folded_head` or `calibrator_mode: runtime_module`.

### A.1.3 Image Size Safety

Problem:

Training produced a PIL `DecompressionBombWarning` for an image over 100M pixels.

That can crash rented GPU training or slow data loading.

Task:

- Add `sn34_discriminator/src/sn34disc/data/image_size_filter.py`.
- Filter manifest rows where width * height exceeds `50_000_000`.
- Also filter missing width/height if image cannot be safely inspected.
- Emit a size-safe strict manifest.
- Emit a JSON summary with kept/dropped rows and top dropped datasets.
- Rebuild the candidate train/validation/calibration split from the size-safe strict manifest.
- All future C.2 training runs must use the size-safe split, not the older split.

Acceptance:

- No image with width * height > `50_000_000` remains in training manifest.
- Report includes dropped sample IDs.
- Size-safe split is rebuilt and has `0` SHA256 leakage and `0` pHash leakage.
- Training reports record the size-safe manifest path and manifest sha256.

### A.1.4 Determinism Helper

Problem:

Training results need to be reproducible before rented GPU runs.

Task:

- Add `sn34_discriminator/src/sn34disc/training/determinism.py`.
- Set `random.seed`, `numpy.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`.
- Set deterministic cuDNN behavior for local reproducibility.
- Record seed and deterministic flags in train reports.

Acceptance:

- Two small probe runs with same seed produce same split order and same first-batch logits.

### A.1.5 MLflow Smoke

Problem:

The training script has MLflow hooks but the local environment may not have MLflow installed or validated.

Task:

- Install or verify MLflow in the training environment.
- Run one small training/eval with `--enable-mlflow`.
- Confirm params, metrics, and artifacts are logged.
- Keep submitted package free of MLflow imports.

Acceptance:

- MLflow run directory exists.
- Train report is logged as artifact.
- Metrics visible for train, val, calibration.

### A.1 Gate

Do not move to bigger training until:

- train-package parity passes
- calibrator embedding path exists
- size-safe manifest and size-safe split exist
- deterministic helper is called by training
- MLflow smoke works or is explicitly deferred with reason
- package parity thresholds are satisfied: fp32 <= `1e-3`, bf16 <= `5e-3`, prediction agreement = `1.0`

## 5. Block B.2: Rental-Grade Data Widening

Goal:

Move from minimum candidate data to rental-grade data before spending serious GPU money.

Current Block B is enough for local candidate comparison.

It is not the final broad training distribution.

### B.2.1 More GAS-Station Weeks

Task:

- Pull additional GAS-Station weeks if available.
- Target at least `4` GAS-Station weeks.
- Keep week metadata in manifest.
- Build recent and old GAS validation slices.
- Implement delta-pull behavior: compare local `gasstation_iso_week` or `gasstation_week` values against upstream available weeks, then pull only missing weeks.
- Do not redownload already-indexed GAS weeks unless the manifest hash or upstream revision changed.
- Write a GAS delta report listing local weeks, upstream weeks, pulled weeks, unavailable weeks, and skipped existing weeks.

Acceptance:

- At least 4 weeks if upstream has them.
- If fewer than 4 exist, report unavailable weeks explicitly.
- Delta report proves the refresh did not duplicate existing weeks.

### B.2.2 Wider Real Data

Task:

- Increase real image coverage toward at least `30,000` rows.
- Prefer broad real sources and current GASBench-configured datasets.
- Include face, document, natural image, OCR/receipt, object, scene, animal, art, low-quality domains.

Acceptance:

- >= `30,000` real rows after strict dedupe if feasible.
- No single dataset dominates more than the configured cap.

### B.2.3 Wider Synthetic Data

Task:

- Increase pure synthetic coverage toward at least `30,000` rows.
- Include more generator families: GAS-Station, Flux, SDXL/SD3, DALL-E style, Midjourney/JourneyDB, Kling, Ideogram, Janus/Nano-Banana, synthetic faces, document fakes.

Acceptance:

- >= `30,000` synthetic rows after strict dedupe if feasible.
- >= `8` generator families.

### B.2.4 Wider Semisynthetic/Hard Data

Task:

- Increase semisynthetic/hard cases toward at least `5,000` rows.
- Focus on face-swap, FakeClue, receipts/document edits, inpainting/editing, low-quality synthetic/real confusion.

Acceptance:

- >= `5,000` semisynthetic/hard rows if available.
- Face-swap and FakeClue-style samples are not underrepresented.

### B.2.4b Generator And Deepfake-Type Taxonomy

Task:

- Add or infer `generator_family_type` in the manifest and audit reports.
- Allowed first-pass values: `diffusion_unet`, `diffusion_dit`, `flow_matching`, `gan`, `autoregressive`, `var`, `face_swap`, `inpainting_edit`, `unknown`.
- Add or infer `deepfake_type` in the manifest and audit reports.
- Allowed first-pass values: `full_synthesis`, `face_swap`, `face_reenactment`, `document`, `satellite_remote`, `semisynthetic`, `localized_edit`, `unknown`.
- Report train/val/calibration counts by `generator_family_type`, `deepfake_type`, `generator_family`, and dataset.
- Use this taxonomy to diagnose whether the sampler/replay buffer is overfitting old GAN or face-swap artifacts while under-covering diffusion, DiT, flow, VAR, and localized-edit cases.

Acceptance:

- Reports show no hidden collapse to one generator family type.
- If `diffusion_unet + diffusion_dit + flow_matching + var` is materially underrepresented, B.2 records it as an OOD risk before Block F.
- The hard-bucket sampler may use this taxonomy only as a balancing signal; it must not create leakage or let one type dominate batches.

### B.2.5 Dataset Failure Audit

Task:

- Recheck datasets that returned unexpectedly few or zero samples.
- Record failure reason: missing files, license, gated, network, GASBench config mismatch, unsupported format, download interruption.
- Write `sn34_discriminator/metadata/dataset_audit.csv`.
- Use CSV for this audit because it is grep-friendly and easy to inspect manually.
- Keep Parquet as the primary format for data manifests, not for this failure audit.

Acceptance:

- Every failed dataset has a reason.
- No silent zero-row dataset is treated as complete.

### B.2.6 Validation Slices

Task:

Add `sn34_discriminator/src/sn34disc/data/build_validation_slices.py`.

Required slices:

- `val_static`
- `val_gas_recent`
- `val_gas_old`
- `val_semisynthetic`
- `val_distorted`
- `val_faces`
- `val_documents`
- `val_low_quality`

Distorted slice defaults:

- JPEG quality around 50
- downscale 2x
- Gaussian blur sigma around 1
- optional mild color/contrast shift

Acceptance:

- All slices are separate from train.
- All slices have SHA256 and pHash leakage check.
- Slice reports include label counts, media counts, dataset counts, generator counts.

### B.2.7 Data Versioning

Task:

- Add DVC for manifests and optionally cached dataset snapshots.
- Track parquet manifests and reports.
- Record manifest sha256 in every training report.

Acceptance:

- `dvc status` clean for tracked manifests.
- Every model run records the manifest path and manifest sha256.

### B.2.9 Rental-Grade Domain Widening

Current B.2 is local-candidate grade. Before Block F rental training, build a broader domain-balanced B.3/B.2.9 manifest that better matches GASBench image coverage.

Task:

- Pull more GAS-Station weeks through the delta-pull flow.
- Pull or verify broad public GASBench domains before rental: documents, receipts, satellite/remote-sensing, medical/scientific, food, animals, driving/street scenes, art, natural images, general AI images, and faces.
- Prioritize sources represented in GASBench configs and BitMind/gasstation Hugging Face mirrors where available: FakeClue-style document/satellite, nano-receipts/receipt-like data, OpenFake/general AI images, DALL-E/JourneyDB/Midjourney/Ideogram/Kling-like data, and broad real-side sources.
- Add or backfill manifest columns: `domain`, `generator_family_type`, `deepfake_type`, `gasstation_iso_week`, and `source_revision`.
- Build `block_b3_strict_deduped_size_safe.parquet` or equivalent with the same SHA256/pHash leakage checks and size-safe filtering as B.2.
- Rebuild all 8 validation slices from the rental-grade manifest.
- Keep old and new GAS weeks in replay; do not train only on the newest week.

Acceptance:

- Target at least `30,000` real rows after strict dedupe if feasible.
- Target at least `30,000` synthetic/semisynthetic rows after strict dedupe if feasible.
- Target at least `4` GAS-Station weeks if upstream has them.
- Target all 8 validation slices at `>=500` rows where data exists; low-row-count slices must be explicitly reported.
- Cross-split SHA256 leakage is `0`.
- Cross-split pHash leakage is `0`.
- No single dataset, generator family, generator-family type, or GAS week silently dominates training batches.
- F.2 rental training is blocked unless B.2.9 passes or the user explicitly accepts the data risk.

### B.2 Gate

Do not rent GPU until:

- size-safe strict manifest exists
- bigger data report exists or explicit reason says current data is enough
- validation slices exist
- leakage is zero across all slices
- dataset audit records failed/missing sources
- manifest versioning exists
- B.2.9 rental-grade domain widening passes or is explicitly waived by the user

## 6. Block C.2: Stronger Local Candidate

Goal:

Beat DINOv3-L frozen probe SN34 `0.817339` with a package-worthy local-global robust single-expert candidate.

Execution rule:

- Use sequential greedy experiments. Lock one axis, then move to the next axis.
- Do not run a combinatorial sweep across resolution, loss, augmentation, sampler, head, tuning mode, and SWA.
- Total target budget is about `17` C.2 candidate runs, not hundreds.
- Each stage winner is selected by calibrated SN34 on the size-safe candidate split, then frozen.

Train-package rule:

- Any change to resolution, head mode, tuning mode, or calibrator invalidates prior parity.
- Re-run train-package parity before a candidate moves to Block D or GASBench.
- Required parity at locked resolution: fp32 max-abs diff <= `1e-3`, bf16 max-abs diff <= `5e-3`, prediction agreement `1.0`.

Calibration rule:

- Calibration is per `(resolution, head_mode, tuning_mode)` triple.
- A calibrator fitted at `224` frozen-CLS is invalid for `384` MAC-LayerNorm or `448` MIL.

### 6.A C.2 Training Defaults

Apply to every C.2 run unless the run report explicitly justifies a deviation.

Optimizer:

- Use AdamW with `betas=(0.9, 0.999)` and `eps=1e-8`.
- Frozen probe/head training uses weight decay `0.05` on Linear/Conv weights only.
- Full fine-tune in Block F uses weight decay `0.02` on Linear/Conv weights only, matching the stronger NTIRE 2026 full-FT prior.
- Use parameter groups.
- Set weight decay `0.0` for all bias parameters, LayerNorm/norm parameters, and register-token parameters.

Learning rate and checkpointing:

- Frozen probe and LayerNorm-only: head LR `1e-3`.
- Block F full fine-tune: backbone LR `1e-5`, head LR `1e-3`.
- Use linear warmup, then cosine decay.
- Scale LR with effective batch size only when the run report records the scaling rule.
- Save best checkpoint by calibrated validation SN34, not raw SN34, val loss, AUC, or accuracy.
- Calibrate on the calibration split at every eval epoch before deciding the best checkpoint.
- Early-stop with patience `2` on calibrated SN34 when running multi-epoch local experiments.

Precision and gradients:

- Use `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` for CUDA training.
- Do not use fp16 for DINOv3.
- Clip gradient norm at `1.0` before `optimizer.step`.
- Use gradient accumulation when local micro-batch is small; target effective batch `16` for local C.2 when feasible.
- Skip optimizer step if grad norm is non-finite and log skipped-step count.
- If VRAM-bound at `384`, `448`, or `512`, enable backbone gradient checkpointing.
- Do not enable `torch.compile` during initial debugging. If enabled later, re-run parity and reject if logits change beyond fp32 <= `1e-3`.

Logging required per epoch:

- Train loss components: CE, focal, Brier, optional AUC/KL/feature-consistency terms.
- Validation and calibration: SN34, MCC, Brier, ECE, real FPR, synthetic FNR, semisynthetic FNR.
- Grad norm pre-clip, skipped-step count, LR, effective batch size, precision mode, and VRAM peak.

### 6.B DataLoader Defaults

- Default `num_workers=4` for CUDA local runs; fall back to `2` if CPU/RAM bound.
- Use `pin_memory=True` on CUDA.
- Use `persistent_workers=True` only when `num_workers > 0`.
- Use `prefetch_factor=2` only when `num_workers > 0`.
- Use `shuffle=False` when a sampler is provided.
- Do not hard-require `multiprocessing_context="spawn"` unless workers touch CUDA.
- For C.2.3 hard sampling, prefer `torch.utils.data.WeightedRandomSampler` with `replacement=True` and `num_samples=len(dataset)` per epoch.
- Never recompute SHA256 or pHash per epoch; read them from manifest columns.

### 6.C Required Tests Before C.2 Locks A Winner

Add `sn34_discriminator/tests/` and keep these tests green before any C.2 stage winner is locked:

- `test_calibrator_fold.py`: verifies current project convention `W_new = W / T`, `b_new = b / T + bias_calib` against explicit head plus calibrator logits.
- `test_hard_bucket_sampler.py`: verifies family cap <= `25%`, dataset cap <= `30%`, and class balance within +/- `5%` over sampled batches.
- `test_head_modes.py`: verifies `cls`, `mac`, `attn_pool`, and `mil_topk` output shape `(B,2)`, finite logits, and correct top-k formula at `224`, `288`, `384`, `448`, and `512`.
- `test_forensic_loss.py`: verifies focal+Brier+label smoothing has finite gradients and matches a fixed reference batch.
- `test_resolution_logit_parity.py`: verifies training-path versus package-path logits at locked resolution within fp32 <= `1e-3` and bf16 <= `5e-3`.

### C.2.0 Resolution Sweep

Task:

- Add `sn34_discriminator/src/sn34disc/evaluation/resolution_sweep.py`.
- Use the locked frozen-CLS DINOv3-L baseline weights.
- Evaluate `224`, `288`, `384`, `448`, and `512` on the size-safe candidate validation split.
- Do not use `488` or any non-multiple-of-16 resolution for ViT/16.
- Compare resize strategies: `center_crop`, `squish`, and `random_resized_crop`.
- `letterbox` is implemented as an additional diagnostic strategy, but it did not beat `288+squish` in the current frozen-reference sweep.
- `squish` means direct resize to the target square size while ignoring aspect ratio; it preserves full image content and is a serious forensic candidate.
- The selected resize strategy must be mirrored exactly in package `model.py`.
- Re-fit calibrator per resolution on the balanced calibration split.
- Measure calibrated SN34, MCC, Brier, ECE, real FPR, synthetic FNR, semisynthetic FNR, and per-batch inference time.
- For any resolution that survives local validation, run GASBench debug end-to-end and capture `batch_inference_time_ms` and `inference_time_ms`.

Acceptance:

- Lock a resolution only if calibrated SN34 improves over the baseline, Brier does not regress by more than `0.005`, and GASBench debug runtime margin is >= `25%`.
- Local C.2.0 lock is currently `288 + squish` from the full size-safe DINOv3-L sweep.
- Focused follow-up tested `256/288/320/336` and `letterbox`; `320+squish` slightly helped the old frozen CLS reference but did not beat the actual current best `mil_topk+hard_bucket` candidate.
- Treat `288 + squish` as the fixed local evaluation path for C.2.1 through C.2.7 unless a later ablation beats it cleanly.
- Do not spend more local RTX 3070 time on `448` or `512` now that `384` already lost to `288` while costing about `2.5x` inference time.
- Re-open `448` and `512` only on the rental-GPU branch in Block F or later debug-only GASBench timing, where H100/A6000-class throughput can test whether the higher-resolution margin is real and still package-safe.
- Aggressive target is `448`.
- `512` is a serious candidate because NTIRE 2026 winners used it, but it is accepted only if GASBench batched runtime and calibration pass. It is not mandatory.
- Mixed full-image/crop inference and dynamic resolution are diagnostic or Block F experiments only. They are not V1 package defaults unless runtime, parity, and calibration pass with margin.

### C.2.1 Forensic Loss Gamma Sweep

Task:

- Update `train_frozen_probe.py` or split out `train_image.py`.
- Add `--loss {ce_brier, forensic}`, `--focal-gamma`, `--focal-alpha`, `--label-smoothing`, `--brier-weight`, and optional `--auc-weight`.
- When C.2.0 is locked, trainer selection must use the locked eval path with per-epoch calibration on the calibration split, not the backbone default image size.
- Sweep focal gamma in `{1.0, 1.5, 2.0}` at focal alpha `0.5`, label smoothing `0.05`, and Brier weight `0.25`.
- Do not hardcode gamma `2.0` as always best.
- Optional pairwise AUC/ranking loss must use `auc_weight <= 0.05`.

Acceptance:

- Train report records loss type, focal gamma, focal alpha, label smoothing, Brier weight, optional AUC weight, and each loss component.
- Lock a loss config only if calibrated SN34 improves over CE+Brier.
- If gamma `2.0` lifts AUC but worsens calibrated SN34, Brier, or ECE, reject it and use gamma `1.5` or CE+Brier.

### C.2.2 Hierarchical Robust Augmentation

Task:

- Add `sn34_discriminator/src/sn34disc/training/augmentations.py`.
- Prefer `torchvision.transforms.v2` where available; do not write exotic custom image code unless the library is missing a required transform.
- L1 clean: resize/center-crop only.
- L2 mild: JPEG q about `85`, blur sigma <= `1.0`, and +/- `10%` brightness/contrast/color.
- L3 moderate: JPEG q about `70`, blur sigma <= `2.0`, downscale `0.5x` then upscale, and mild noise.
- L4 heavy: JPEG q about `50`, noise sigma about `0.05`, color jitter about +/- `20%`, and light geometric distortion.
- Train at L2 default first; evaluate L1-L4 separately.
- Keep calibration fitting clean unless explicitly calibrating a distorted deployment path.
- Add optional `--augmix` only after base L1-L4 augmentation works.
- AugMix starts with canonical defaults `m=3`, `w=3`, `d=-1` unless a specific run cites a different source.
- Sweep `m=6` only if AugMix is selected as a real C.2 candidate and the previous report justifies extra tuning.

Acceptance:

- Train report records augmentation policy version and per-level probabilities.
- L2/L3/L4 improve `val_distorted` SN34 without regressing `val_static` by more than `0.03` SN34.
- Augmentation is disabled for normal calibration fitting.

### C.2.2b Pairwise Distortion Consistency

This is LPT-inspired from `arXiv:2604.12307`, but C.2 borrows only the pairwise consistency idea. Do not add LoRA here; LoRA stays in Block F.

Task:

- For each training image `x`, create a distorted view `x_hat` with the locked L2/L3 augmentation.
- Forward clean `x` to `logits_clean`.
- Forward distorted `x_hat` to `logits_distorted`.
- Add KL consistency between `softmax(logits_clean)` and `softmax(logits_distorted)` with `alpha_kl=0.5`.
- Optional feature MSE is allowed only if pooled features are exposed cleanly; start `beta_feature=0.25`.
- Cost is about `2x` forward per step; halve local effective batch if VRAM-bound.

Acceptance:

- Pairwise consistency is optional and accepted only if calibrated SN34 improves and Brier does not worsen versus the single-forward baseline.
- Report KL loss, optional feature MSE, effective batch size, and runtime impact.

### C.2.2c DCPT-Style Degradation Consistency Fallback

This is based on the 2026 degradation-consistent paired-training direction (`arXiv:2604.10102`). It is training-only and adds zero inference overhead if accepted.

Use this only if C.2.9 shows a real `val_distorted` or low-quality weakness.

Task if triggered:

- For each image, build a clean view and a degraded view using realistic JPEG, resize/downscale-upscale, blur, noise, and mild color shifts.
- Forward both views.
- Train with the normal forensic loss on both views.
- Add symmetric KL between clean-view and degraded-view probabilities.
- Add feature consistency using cosine distance or MSE only if the selected model exposes stable pooled features.
- Start with `alpha_kl` in `[0.25, 0.5]` and `beta_feature` in `[0.05, 0.25]`.

Acceptance:

- `val_distorted` improves.
- `val_static` calibrated SN34 does not regress by more than `0.01`.
- Brier and ECE do not regress.
- Runtime impact is training-only; package inference path stays unchanged.
- DCPT L2 with `alpha_kl=0.25` is provisionally accepted as the current C.2 candidate: locked SN34 `0.887507`, `val_distorted` SN34 `0.830044`, and GAS-old FNR `0.023952`.
- Document replay repair was tested and rejected. Continue with DCPT L2 as the current best candidate and carry document weakness as a documented low-row-count warning.

### C.2.3 Hard-Bucket Sampler With Family Diversity

Task:

- Add `sn34_discriminator/src/sn34disc/data/hard_bucket_sampler.py`.
- Read the current best DINOv3-L failure parquet/report.
- Compute per-row weight as family-balanced base weight multiplied by bucket oversample factor.
- Upweight: GAS-Station false negatives, face-swap semisynthetic false negatives, FaceDisguiseDB real false positives, and FakeClue/document misses.
- Cap any single generator family at `25%` of a batch.
- Cap any single dataset at `30%` of a batch.
- Keep class balance within +/- `5%` of 50/50 real/positive.

Acceptance:

- Sampler report shows before/after bucket weights and per-family batch share.
- A/B compare sampler off vs family-diverse hard sampler at locked resolution/loss.
- Lock sampler only if calibrated SN34 improves and no family dominates batches.
- Current local decision: `hard_bucket` remains locked for the local C.2 path with `layernorm + mil_topk + forensic gamma=2.0 + augmentation=off + 288/squish`.
- Current hard-bucket result: SN34 `0.804909`, Brier `0.044615`, ECE `0.018436`, MCC `0.870674`, semisynthetic FNR `0.279070`.
- Hard-bucket improves SN34/Brier/ECE and semisynthetic FNR versus sampler off, but real FPR worsens; multi-slice validation must watch real false positives.

### C.2.4 Head Mode A/B

Task:

- Extend `models/dinov3_binary.py` with `head_mode={cls, mean_patch, mac, attn_pool, mil_topk}`.
- MAC: concat CLS, mean register tokens if present, and mean patch tokens; then LayerNorm and small Linear/MLP head.
- Attention pooling: learned lightweight query/attention pooling over patch tokens, fused with global logits.
- MIL top-k: apply shared Linear(D -> 2) to patch tokens, rank by synthetic probability/logit, average top-k patch logits, and fuse with CLS/MAC logit.
- Use `k = max(8, ceil(0.1 * N_patches))`.
- Respect DINOv3 token layout: token `0` is CLS, next `num_register_tokens` are register tokens if present, remaining tokens are patches.

A/B order:

- Run `cls` baseline, then `mean_patch`/`mac`, then `attn_pool`, then `mil_topk` at the locked resolution/loss/sampler.
- Lock by calibrated SN34 plus critical-bucket behavior.
- If MAC wins aggregate SN34 but MIL reduces face-swap FNR by >= `5` percentage points without Brier regression, prefer MIL.

Acceptance:

- Each head reports calibrated SN34, Brier, ECE, face-swap FNR, GAS-Station FNR, and real FPR.
- Winning head beats CLS-only on calibrated SN34 with no critical-bucket regression > `5` percentage points.
- Current local decision: `mil_topk` is the winning head for the local path. `mac` was close, `attn_pool` did not win, and `cls` is no longer the preferred C.2 head.

### C.2.5 GenD LayerNorm-Only Tuning Branch

Task:

- Add `--tuning-mode={frozen, layernorm, frozen_with_metric_head}`.
- Completed exact run: `DINOv3-L`, `288+squish`, `head_mode=mil_topk`, `loss=forensic`, `focal_gamma=2.0`, `sampler=hard_bucket`, `augmentation=off`, `tuning_mode=layernorm`.
- For LayerNorm mode, freeze every backbone parameter with `requires_grad_(False)`.
- Unfreeze only LayerNorm/norm parameters and the classifier head.
- Do not use `peft`; submitted package code must never import `peft`.
- L2-normalize the pooled feature before the classifier.
- Optional metric loss such as ArcFace-style margin or supervised contrastive can be an ablation only.
- Record trainable parameter count and percentage.

Caveat:

- GenD-style results depend heavily on paired data assumptions. BitMind candidate data is mostly unpaired across generators, so expect a smaller lift. Do not block C.2 if LayerNorm-only does not beat frozen-probe.

Acceptance:

- A/B compare frozen vs LayerNorm at locked resolution/loss/sampler/head.
- Lock winner by calibrated SN34.
- LayerNorm result beats the previous frozen-backed local C.2 baseline: SN34 `0.885354` vs `0.804909`, Brier `0.026131` vs `0.044615`, MCC `0.926687` vs `0.870674`, semisynthetic FNR `0.000000` vs `0.279070`.
- LayerNorm is locked as the current tuning winner, subject to C.2.9 multi-slice and C.2.10 LOGO gates.
- Do not package this candidate until multi-slice, LOGO, package parity, and calibrator folding/embedding pass.

### C.2.6 Optional Effort SVD Branch

Do not block C.2 on Effort.

Task if attempted:

- Add `--tuning-mode=orthogonal_svd`.
- Follow Effort-style orthogonal/SVD adaptation from `arXiv:2411.15633`.
- Target about `0.2M` trainable parameters.

Acceptance:

- Compare against the LayerNorm/frozen winner.
- Lock only if calibrated SN34 improves and Brier does not regress.

### C.2.6b Optional FGTS / Fisher Token Selection Branch

Do not replace the current `mil_topk` winner blindly.

Use FGTS only as an A/B after C.2.9 and C.2.10 explain whether patch-token selection or OOD generator behavior is still weak.

Task if attempted:

- Compute Fisher discriminability scores over DINOv3 patch-token positions on the training split.
- Try top-K patch-token pooling with `K in {10, 25, 50}`.
- Compare against `mil_topk` at the locked `(288, squish, forensic gamma=2.0, hard_bucket, layernorm)` path.
- Keep calibration per head mode.

Acceptance:

- FGTS beats `mil_topk` on calibrated SN34 or improves LOGO worst-family score without Brier/ECE regression.
- If FGTS simplifies the head but does not improve score, keep it as a diagnostic only.
- If FGTS hurts `val_distorted`, reject it for V1 because GAS/BitMind data may be transformed.

### C.2.7 SWA / EMA Optional Stabilizer

Task:

- Use `torch.optim.swa_utils` or simple checkpoint averaging across the last `3` to `5` epochs.
- Treat EMA/SWA as a stabilizer, not the main win.

Acceptance:

- Accept only if calibrated SN34 and Brier both stay equal or improve.
- Reject otherwise.

### C.2.8 Final Candidate V2 Training

Task:

- Train DINOv3-L candidate v2 on the size-safe split with all locked stages: resolution, loss, augmentation, sampler, head, tuning, and optional SWA/EMA.
- Use `3` epochs default.
- Batch size likely <= `4` on local RTX 3070 Laptop GPU; larger batches are deferred to Block F.
- Log to MLflow.
- Record manifest path, manifest sha256, code git commit, and locked config.
- If high resolution is VRAM-bound, use gradient checkpointing before reducing resolution.
- Do not use `torch.compile` for the first clean run; if used later, re-run parity and logit-difference gates.

Acceptance:

- Calibrated val SN34 >= `0.85` on size-safe candidate validation.
- Failure-bucket report produced.
- Train-package parity re-run and passes at locked resolution.

### C.2.9 Multi-Slice Validation

Task:

- Evaluate candidate v2 on `val_static`, `val_gas_recent`, `val_gas_old`, `val_semisynthetic`, `val_distorted`, `val_faces`, `val_documents`, and `val_low_quality`.
- Report SN34, MCC, Brier, ECE, real FPR, synthetic FNR, and semisynthetic FNR per slice.

Thresholds:

- `val_static` SN34 >= baseline `0.817`.
- `val_gas_recent` has no regression versus baseline/recent score when enough rows exist.
- `val_semisynthetic` SN34 >= baseline minus `0.03`.
- Face-swap or semisynthetic FNR <= `20%`.
- GAS-Station FNR <= `5%` when evaluated on enough GAS rows.
- FaceDisguiseDB FPR <= `3%`.
- Overall real FPR <= `4%`.
- If a B.2 slice is skipped due low row count, record that explicitly and do not pretend the gate passed.
- Bootstrap calibrated SN34 with `1000` resamples and report median, p2.5, and p97.5.
- A candidate is clearly better only if candidate p2.5 exceeds baseline p97.5. If intervals overlap, retest or require more data before locking.

### C.2.10 Leave-One-Generator-Out

Task:

- Add `sn34_discriminator/src/sn34disc/evaluation/leave_one_generator_out.py`.
- Hold out at least: `gasstation`, `sd-family`, `flux`, `midjourney/journeydb`, and `face-swap`.
- For each family, train without that family and evaluate on it when compute allows; otherwise start with held-out-family evaluation and mark it as approximate.

Acceptance:

- Worst-family SN34 >= `0.65`, or >= baseline LOGO minus `0.05`, whichever threshold is higher.
- Worst family drives the next hard-bucket cycle.

### C.2.11 Calibration Gate

Task:

- Fit calibrator per locked `(resolution, head_mode, tuning_mode)` on the balanced calibration split.
- Compare temperature-only versus temperature plus two-class bias.
- Reject calibration if validation or any required slice SN34 regresses.

Acceptance:

- Brier and ECE improve.
- Calibrated SN34 does not regress materially.
- Calibrator can be folded into the head with the current project convention: `W_new = W / T`, `b_new = b / T + bias_calib`.
- Save a 15-bin reliability table and diagram for every final C.2 candidate.
- Reject calibrator if temperature is outside `[0.5, 2.0]` or absolute bias exceeds `1.0`, unless a report explicitly justifies the exception.
- If logits are clipped before softmax, use the same `[-15, 15]` clipping in training, evaluation, and package code.

### C.2.12 Failure-Directed Research Decision

Do not add another paper idea until C.2.9 and C.2.10 identify the failure mode.

Decision map:

- If `val_distorted` or `val_low_quality` fails, try C.2.2c DCPT-style degradation consistency before heavier random augmentation.
- If LOGO or held-out-family fails, improve B.2 family/type balance, then test FGTS and PE/MetaCLIP2 frozen probes.
- If face or semisynthetic slices fail, inspect `mil_topk` patch evidence and consider local-crop or GLASS-style diagnostic, not a V1 package default.
- If Brier/ECE fails, fix calibration before changing architecture.
- If runtime fails, reduce multiview/high-resolution ideas before changing the trained model.

### C.2 Exit Gate

All required:

- Calibrated val SN34 >= `0.85` on size-safe candidate split.
- All required per-slice thresholds in C.2.9 pass or have a documented low-row-count skip.
- LOGO worst-family SN34 >= `0.65`.
- Train-package parity passes at locked resolution: fp32 <= `1e-3`, bf16 <= `5e-3`, prediction agreement `1.0`.
- GASBench debug runtime margin >= `25%` at locked resolution.
- Calibrator is embedded or foldable into the head.
- Failure-bucket report improves against DINOv3-L baseline on at least two of: face-swap/semisynthetic, GAS-Station, FaceDisguiseDB/real FPR.

If any gate fails, do not proceed to Block D. Iterate inside C.2 with a written hypothesis.

## 7. Block D: Package Real Candidate

Goal:

Convert the best local candidate into a server-compatible Safetensors package.

### D.1 Export Candidate

Task:

- Extend `export_dinov3_frozen_package.py` for the selected candidate.
- Include backbone config, processor config, backbone weights, head weights, and calibrator.
- Ensure no runtime network.
- Ensure no training-only imports.

Acceptance:

- Package directory contains only required files.
- Package `model.py` defines `load_model`.
- Package forward accepts uint8 `[B,3,H,W]`.
- Package outputs raw logits `[B,2]`.

### D.2 Preflight

Task:

- Run import validator.
- Run offline package test with network blocked.
- Run fp32 and bf16 paths.
- Run no-NaN/no-Inf checks.
- Run golden logits regression.
- Run train-package parity.

Acceptance:

- Every preflight report has `status: pass`.
- Package works under wiped HF cache.
- Train-package parity runs at the candidate's locked resolution, not at default `224`.
- A second parity run is required after calibrator folding to prove the folded head still matches calibrated training logits within fp32 <= `1e-3` and bf16 <= `5e-3`.
- Package `model.py` accepts uint8 NCHW image input and emits raw `[B,2]` logits, never softmax probabilities.
- Package `model.py` internally resizes to the locked resolution if needed, rather than assuming external wrappers will never drift.
- Package preflight runs batch sizes `1`, `8`, and `32`.
- Package preflight checks deterministic forward on identical input: fp32 diff <= `1e-7`, bf16 diff <= `1e-4`.

### D.3 ZIP And Manifest

Task:

- Create ZIP.
- Create package manifest.
- Record sha256.
- Record parity status.
- Record calibrator embedded status.
- Record slot intent as `candidate`, not champion.

Acceptance:

- ZIP loads locally.
- ZIP size <= `5 GB`.
- Manifest is complete.
- Manifest records locked resolution, head mode, tuning mode, calibrator mode (`folded_head` or `runtime_module`), parity max-abs diff for fp32 and bf16, and golden logits sha256.

### D Gate

Do not benchmark candidate in GASBench until:

- package export passes
- package preflight passes
- train-package parity passes
- calibrator is active in package

## 8. Block E: GASBench Candidate Benchmarks

Goal:

Test the packaged candidate under the same harness shape as BitMind evaluation.

### E.1 Debug

Run GASBench debug on the packaged candidate.

Acceptance:

- Loader works.
- No import failures.
- No runtime dtype failures.
- Finite logits for all tested batches.

### E.2 Small

Run GASBench small.

Acceptance:

- SN34 >= `0.55`.
- Reported `batch_inference_time_ms` p95 <= `75%` of the accepted small-mode runtime budget.
- Brier <= local validation Brier + `0.02`.
- Prediction agreement versus local validation on the same image hashes, where available, >= `0.95`.

### E.3 GAS-Station Only

Run GASBench GAS-Station-only.

Acceptance:

- Candidate does not collapse on fresh GAS-Station.
- Failure buckets are understood.
- GAS-Station-only failures are compared against local `val_gas_recent`.

### E.4 Full

Run full only after debug, small, and GAS-Station-only are clean.

Acceptance:

- SN34 >= `0.70`.
- Absolute difference between full GASBench SN34 and local validation SN34 <= `0.05`.
- Runtime margin >= `25%` on every batch and on full-run total.
- No silent dtype downgrade; bf16 package path stays bf16 end-to-end when bf16 is selected.

### E Gate

Stop and report after Block E.

Do not rent GPU automatically.

User must approve Block F spending.

## 9. Block F: Rented GPU Serious Training

Goal:

Use rented GPU only after the local package and GASBench path are correct. Block F is calibration-first, data-first, and package-gated; it is not a blind jump to the biggest backbone.

Required before renting:

- Block A.1 passed.
- Block B.2 passed or explicitly accepted.
- B.2.9 rental-grade domain widening passed or was explicitly waived by the user.
- Block C.2 produced a package-worthy candidate that passes the C.2 Exit Gate.
- Block D package path passed.
- Block E GASBench debug, small, GAS-Station-only, and full all passed, unless the user explicitly chooses a research rental before full.
- `sn34_discriminator/src/sn34disc/training/distributed.py` exists with a FSDP2 scaffold using the 2026 `torch.distributed.fsdp.fully_shard` API or a documented compatibility fallback.
- The distributed scaffold self-test runs a 2-step toy backward pass locally before any rental is approved.

Recommended rental environment:

- A100 80GB/H100/A6000-class GPU for DINOv3-L LoRA and DINOv3-H+ experiments.
- Persistent storage for manifests, Hugging Face cache, DVC/cache, checkpoints, and package artifacts.
- Snapshot data, not streaming, for pushable candidates.
- bf16 training for DINOv3; do not use fp16 as the training default.

### F.1 Logit-Shift Calibration Before Rental

Run before any paid training.

Task:

- Implement scalar logit-shift calibration from `arXiv:2602.01973` on the current locked package.
- Fit on target-style samples, preferably `val_gas_recent + val_static`; keep the fitting set separate from final validation where possible.
- Compose with current project convention: `z_cal = z / T + bias_calib - [alpha, -alpha]`.
- Re-export or update package calibration.
- Re-run train-package parity and package preflight.

Acceptance:

- Brier improves on the locked validation path or on target-style validation.
- No required slice regresses by more than `0.01` SN34.
- Train-package parity remains within fp32 <= `1e-3`, bf16 <= `5e-3`.
- Do not claim a guaranteed Brier target from the paper; it reports accuracy gains, so this is accepted only by local metrics.

### F.2 First Rental: DINOv3-L RSLoRA Pairwise

This is the first serious rental path because DINOv3-L is already package-proven locally.

Task:

- Backbone: `facebook/dinov3-vitl16-pretrain-lvd1689m`.
- Use RSLoRA as the default PEFT path: `use_rslora=True`.
- Start with LoRA `r=32`, `alpha=64`. This is the F.2 default because NTIRE 2026 Shallow Real used DINOv3-L LoRA `r=32`, `alpha=64`, and rental time should not be spent on an under-capacity r16 first pass.
- Do not use `r=64` for DINOv3-L unless `r=32` clearly underfits and memory/runtime remain safe. Reserve `r=64` primarily for the DINOv3-H+ F.3 branch.
- Target attention q/k/v/o and FFN/MLP linear modules if memory permits. If all-linear is unstable, fall back to q/k/v/o plus the main MLP projections.
- Use PEFT only in training; merge adapters before export and never import PEFT in submitted `model.py`.
- Head: make `mac` the primary F.2 rental head. MAC means CLS + DINO register tokens + mean patch token passed through the classifier MLP. Keep `mil_topk` as the comparison branch because it won locally under LayerNorm-only, but do not assume it remains best after LoRA/high-resolution training.
- Training resolution: use deterministic bucketed dynamic training over `{288, 384, 448}` with `squish` resize. Package inference must still lock one deterministic resolution after the sweep.
- Post-training inference sweep: evaluate `384`, `448`, and `512`, each with fresh T+bias+alpha calibration and GASBench timing, then lock the best SN34/Brier/runtime point.
- Loss: LPT-style pairwise loss: `CE_or_focal(clean) + CE_or_focal(distorted) + 0.25*Brier + 0.5*KL(clean, distorted) + 0.25*feature_MSE`.
- Use clean and distorted views of the same image in the same batch. Every paired sample may have a distorted view, but the clean forward remains present.
- Add PPL-style patch training as a hard F.2 default: Random Patch Replacement (RPR) plus patch-wise contrastive learning. RPR randomly substitutes synthetic patches with real counterparts during training, forcing the model to learn artifacts in every region; patch-wise contrastive enforces consistent classification across all patches. Start with `rpr_prob=0.5`, `rpr_patch_grid=4x4` to `8x8`, `patch_contrastive_weight=0.1` to `0.2`. Training-only, no package inference cost. Reference: ICLR 2026, arXiv 2504.01396. This directly targets few-patch bias, which is the dominant failure mode for patch-token heads (mil_topk, MAC) on unseen generators.
- Add pairwise AUC/ranking loss only as a low-weight auxiliary: start `auc_weight=0.03` to `0.05`. Reject or reduce it if Brier/ECE worsens, because SN34 is calibration-heavy.
- AuxFFN: enable the LPT-style inverted-bottleneck feature correction network for distorted features during training. It is training-only and must not be exported into the package unless the package explicitly needs it and passes parity.
- Add supervised contrastive loss as a low-weight auxiliary: `scl_weight=0.05`. Reject or reduce it if Brier/calibration worsens.
- Add deep supervision on the last 4 DINOv3 layers: auxiliary heads with dropout around `0.2`, total aux weight around `0.3`, final package inference using only the final head.
- Augmentation: NTIRE/LPT-style random-composition degradation. Include JPEG/recompression, Gaussian/lens blur, downscale/upscale, noise, speckle, organic moire, tone curve, color shift/jitter, brightness/contrast, and mild spatial jitter or crop/resize size simulation. Sample severity around Gaussian mean `mu=3`, `sigma=1` over bounded levels.
- Sampler: hard-bucket + family-diverse + `gasstation_iso_week` caps so no fresh week or failure bucket dominates.
- Keep GAS <= `20–26%` of fake training rows unless a run explicitly studies fresh-GAS specialization. The B.2.9 lesson is that GAS dominance collapses broad GASBench performance.
- Run a checkpoint race across raw best, EMA, BEMA, and SWA/averaged-final checkpoints. Select only by calibrated SN34 and Brier after package-style evaluation.
- Refit T+bias and logit-shift alpha after training.

Acceptance:

- Beats the current alpha champion, not the old C.2 winner. Current reference: E.2 small SN34 `0.8723`, Brier `0.0296`, accuracy `96.2%`, MCC `0.924`.
- Target F.2 gate: SN34 > `0.8723` and Brier <= `0.025` on GASBench small or the closest allowed target-style benchmark.
- At least 6 of 8 slices improve or remain within no-regression tolerance.
- No slice regression > `0.03` SN34 without a written reason.
- GASBench small completes within the runtime budget with at least `25%` margin.

### F.3 Parallel Rental Lanes: H+, 7B, And Heterogeneous Fusion

Run only after F.2 code readiness is complete and at least one DINOv3-L RSLoRA F.2 run has established a package-safe baseline. If rental compute is available, run H+@512, 7B, and heterogeneous fusion as parallel lanes rather than waiting weeks between them. The winner is chosen by GASBench-style SN34, Brier, runtime, ZIP/upload viability, and train-package parity.

Lane F.3A: high-resolution DINOv3-H+:

- DINOv3-H+ at `512`.
- Use RSLoRA + LPT-style pairwise loss + logit-shift/T+bias calibration.
- Start LoRA `r=32`, `alpha=64` on DINOv3-H+. Test `r=64`, `alpha=64` only if r32 underfits and training is stable. RSLoRA is required for `r>=32`.
- Use the same Block F stack as F.2: MAC primary, LPT, PPL, AuxFFN, SCL, deep supervision, drop path, PMM distortions, low-weight AUC loss, GAS-week caps, and raw/EMA/BEMA/SWA checkpoint race.
- Use MAC as the primary head; compare `mil_topk` or `attn_pool` only if MAC fails the Brier/SN34 gate.
- Prefer LoRA/partial tuning before full fine-tune unless the user explicitly approves full FT.
- `512` is a serious Block F candidate because NTIRE 2026 top systems used high-resolution DINOv3 routes, and `512` exposes many more patch tokens than `288`.
- Gate: SN34 >= F.2 winner + `0.005` to `0.01` and Brier <= F.2 winner Brier.

Lane F.3B: DINOv3-7B measured branch:

- DINOv3-7B is allowed by the SN34 package contract if it loads offline, emits deterministic raw logits, passes parity, and finishes GASBench. Treat it as a serious measured branch when rental compute is available, not as a myth or automatic winner.
- Test `288` and `384` first. Try `512` only if a rental timing smoke proves package runtime, VRAM, and full 55k wall-time margin.
- Use internal sub-batching if needed, but measure the true throughput penalty. Do not assume training GPU VRAM removes evaluator runtime constraints.
- Track ZIP size, R2/upload practicality, import time, batch-32 latency, and full 55k wall-time estimate.
- Ship 7B only if SN34 >= H+@512 by at least `0.005`, Brier <= H+ Brier, and package/runtime gates pass. If it only improves AUC or accuracy while Brier/runtime worsens, do not ship it.

Lane F.3C: heterogeneous two-expert fusion:

- Train a MetaCLIP2 huge-quickgelu route, SigLIP2-giant route, or PE/Perception Encoder route as a decorrelated second expert.
- MetaCLIP2 has stronger NTIRE-style fusion precedent; SigLIP2 is a credible A/B because it may decorrelate from DINOv3 and MetaCLIP2 on natural-image and deepfake cues.
- Fuse with the DINOv3-L/H+ winner in evidence space, not probability space: compute `evidence = logit_fake - logit_real` per expert, learn fusion weights on the calibration split, then reconstruct/fold calibrated logits for the package path.
- Recalibrate fused logits with T+bias and optional logit-shift.
- Gate: Brier improves by at least `0.001` versus the best single branch or SN34 improves by at least `0.005` with no Brier regression.

Optional C-RADIOv4 research branch:

- C-RADIOv4-H is allowed only as an F.3b/F+ experimental heterogeneous expert, not as the primary required Expert B.
- Rationale: C-RADIOv4-H is a real 2026 backbone distilled from SigLIP2, DINOv3, and SAM3 with strong dense/any-resolution features, but it is not yet proven in this repo or in BitMind SN34.
- Gate it like MetaCLIP2/PE: package-safe construction, offline weights, evidence-space fusion, fresh calibration, and Brier/SN34 improvement. If it does not beat MetaCLIP2/PE or the DINO-only fusion, drop it.

### F.4 Mixed-Size And Multiview/TTA Experiments

Mixed-size training:

- Allowed in Block F for robustness.
- Use resolution buckets, not arbitrary random sizes: `288`, `384`, `448`, `512`.
- Keep deterministic evaluation resolutions.
- Calibrate separately for every package resolution or deterministic package schedule.
- Do not export random dynamic-resolution inference.

Very-high-resolution research:

- Do not use `1100` as a package resolution.
- If testing very high resolution, use deterministic multiples of 16 such as `1024` or `1152`.
- Keep `1024/1152` research-only unless runtime, calibration, package parity, and GASBench timing pass with margin.

Multiview/TTA:

- Views may include original, horizontal flip, and one deterministic crop/direct-resize view.
- Fuse raw logits before softmax.
- Recalibrate fused logits.
- Gate by Brier, calibrated SN34, deterministic parity, package size, and runtime margin.
- Do not make multiview/TTA a V1 default before timing evidence.

### F.5 Stop And Report

- Stop after F.2/F.3/F.4 and write a report.
- Do not auto-progress to testnet or mainnet.
- User must approve any Block G/Testnet transition.

### F Slot Strategy If Three Image Slots Are Confirmed

Do not use all slots for the same model family.

- Slot 1: champion/current safe package, initially the DINOv3-L package that passed Blocks D/E; replace with the F.2 DINOv3-L RSLoRA winner once it clears D/E.
- Slot 2: high-resolution single-model lane, preferably DINOv3-H+@`512` (F.3A) using the same Block F stack; DINOv3-7B@`288/384` (F.3B) is a co-equal measured candidate for this slot if rental compute and ZIP/runtime gates allow.
- Slot 3: heterogeneous fusion lane, primary path is best DINO route plus MetaCLIP2 (huge-quickgelu) or SigLIP2-giant via evidence-space fusion (`logit_fake - logit_real`) with learned weights and fresh recalibration of the fused logits. This is a primary SN34/Brier branch, not a fallback, because decorrelated experts are the strongest Brier-side win.
- Keep rollback package ready before replacing any slot.
- Do not infer competitors are using 7B from leaderboard rank alone; leaderboard scores do not reveal package architecture.

Infrastructure tasks:

- Add or finalize distributed/FSDP2 training with the 2026 `torch.distributed.fsdp.fully_shard` API for multi-GPU or large-backbone runs.
- Do not start DINOv3-H+, heterogeneous fusion, or 7B rented training without this scaffold.
- Log all runs with MLflow.
- Use DVC/manifest hashes.
- Track GPU cost.
- Export only merged/package-safe weights.
- Add `sn34_discriminator/scripts/rent_box_setup.sh` before rental: install `uv`, create environment, install pinned deps, configure HF/DVC cache, run determinism self-test, and run FSDP2 toy backward self-test.
- Add `sn34_discriminator/scripts/rent_box_smoke.sh`: run the locked C.2 winner config for `100` steps and assert loss decreases and gradients stay finite.
- Add or maintain `uv.lock` for the rented box environment.
- Add `artifacts/reports/rent_cost_<run_id>.json` with GPU type, GPU count, price per hour, timestamps, total cost, run id, and candidate config sha256.
- Optional Block F only: `bitsandbytes` 8-bit AdamW behind `--optimizer adamw_8bit`; submitted package must never import `bitsandbytes`.

F Gate:

- Rented winner beats local C.2 winner by meaningful SN34 margin.
- Rented winner passes Blocks D and E again.
- Cost is recorded.
- If DINOv3-H+, heterogeneous fusion, mixed-size, multiview, or 7B was attempted, FSDP2/Accelerate launch logs and runtime/ZIP evidence are preserved.

## 10. Block G: Testnet Week

Goal:

Run production-style operation for about one week before mainnet.

Tasks:

- Verify testnet netuid from current repo before use.
- Verify wallet/hotkey.
- Push only package that passed Blocks D and E.
- Confirm `submissions_max` from live response.
- Record slot behavior.
- Run drift monitor daily.
- Pull fresh GAS-Station data mid-cycle.
- Rebuild manifest safely.
- Recalibrate candidate.
- Rehearse rollback.
- Produce weekly report.

G Gate:

- 7 days stable testnet.
- One rollback rehearsal complete.
- One refresh cycle complete.
- Local vs testnet gap is understood.

## 11. Block H: Mainnet Decision

Goal:

Push only after local, GASBench, rented, and testnet gates prove the model is safe.

Tasks:

- Re-run current contract verification.
- Re-read push CLI help.
- Confirm mainnet netuid `34`.
- Confirm wallet/hotkey.
- Confirm package hash.
- Confirm rollback package.
- Confirm slot strategy.
- Push with official `gascli d push`.
- Do not reimplement upload, presigned URL, Epistula, or zip logic.
- Record the previous known-good package path and sha256 before any push.
- Record slot id and slot role before push.
- Keep rollback package local and verified.

Rollback procedure:

- If post-push score drops by more than `0.05` SN34 versus expected local/GASBench result, stop candidate pushes.
- If slot semantics allow replacement, re-push previous known-good rollback package to the affected slot.
- If multiple slots are available, switch active strategy back to champion/rollback slot and leave the bad candidate untouched until behavior is understood.
- Record rollback command, package sha256, timestamp, slot id, and observed recovery.
- Do not push another experimental package until failure buckets and package parity are rechecked.

H Gate:

- Push only if candidate score, runtime, calibration, rollback, and slot rules are all acceptable.
- Rollback package and rollback command are documented before mainnet push.

## 12. Block I: Weekly Continual Loop

Goal:

Keep the miner competitive after first push.

Weekly order:

- Monday: pull new GAS-Station data.
- Tuesday: rebuild manifests and replay buffer.
- Wednesday: train/recalibrate candidate.
- Thursday: package and run preflight/GASBench small.
- Friday: push only if candidate beats champion by threshold.
- Weekend: failure analysis, cost report, drift report.

Required modules:

- `monitoring/drift_monitor.py`
- `monitoring/cost_tracker.py`
- `monitoring/gpu_health.py`
- `monitoring/weekly_report.py`
- `training/replay_buffer.py`
- optional `monitoring/threshold_tracker.py`

GAS-Station refresh rule:

- Pull only missing GAS weeks by comparing local manifest weeks against upstream weeks.
- Keep a rolling replay buffer with previous weeks so the model does not overfit the newest GAS data.

Weekly gate:

- Do not push if Brier worsens.
- Do not push if GAS-Station-only regresses.
- Do not overwrite champion without rollback.

## 13. Immediate Next Checklist

A.1 leftovers:

1. Wire calibrator embedding/folding in package export using current project convention `W_new = W / T`, `b_new = b / T + bias_calib`.
2. Make the size-safe B.2 split the only default manifest in `train_frozen_probe.py` and all C.2 entrypoints. Move old non-size-safe split parquets to `sn34_discriminator/artifacts/manifests/_deprecated/` or hard-block their use behind an explicit `--allow-deprecated-manifest` flag. Record the deprecation in `data_registry.jsonl`.
3. Add FSDP2 scaffold stub at `training/distributed.py` with a 2-step toy backward self-test.

B.2 leftovers that can run in parallel with C.2.0:

4. Keep GAS-Station delta-pull report current.
5. Keep `metadata/dataset_audit.csv` current for failed or zero-row datasets.
6. Keep validation slices rebuilt from the active size-safe split.
7. Keep DVC/manifest sha256 tracking in every train report.
7a. Add `generator_family_type` and `deepfake_type` audit columns/reports before any Block F data widening run.
7b. Add B.2.9 rental-grade domain widening plan before Block F: more GAS weeks; broad docs/receipts/satellite/medical/food/animals/driving/art/general-AI/faces coverage; `domain`, `generator_family_type`, `deepfake_type`, `gasstation_iso_week`, and `source_revision`; target `30k` real, `30k` synthetic/semisynthetic, `4` GAS weeks, all 8 slices `>=500` rows where feasible.

C.2 sequential execution:

8. Done: add C.2.0 resolution sweep evaluator. Local lock is `288 + squish`; `448/512` are deferred to rental/debug timing.
9. Done: wire locked `288 + squish` calibrated eval into the trainer and use it as the checkpoint-selection path for local C.2 ablations.
10. Done enough for current path: wire C.2.1 forensic loss. Current best uses `focal_gamma=2.0`; gamma `1.0` remains optional low-value completeness.
11. Done as module/smoke only: add C.2.2 hierarchical augmentation L1-L4 and canonical AugMix optional branch. Current local winner keeps augmentation `off`; next augmentation retry should be JPEG/degradation-focused, not generic heavier augmentation.
12. Deferred optional: add C.2.2b pairwise distortion consistency only after C.2.5 if Brier/SN34 still need robustness help.
13. Done: add C.2.3 family-diverse hard-bucket sampler. Current local lock is `hard_bucket`.
14. Done: add C.2.4 head mode A/B. Current local lock is `mil_topk`.
15. Done: add/run C.2.5 GenD LayerNorm-only A/B on `DINOv3-L + 288/squish + mil_topk + forensic gamma=2.0 + hard_bucket + augmentation=off`. Current lock is `tuning_mode=layernorm`.
16. Optional: add C.2.7 SWA/EMA stabilizer only if validation exposes instability or Brier drift.
17. Treat the 1-epoch LayerNorm run as the current C.2.8 candidate unless validation shows it needs a longer run.
18. Done: run C.2.9 multi-slice validation with bootstrap CI. Result: `val_static`, `val_faces`, and `val_low_quality` are strong; `val_distorted`, `val_documents`, and GAS-old FNR need attention.
19. Done first-pass: run C.2.10 approximate held-out-family evaluation. Worst evaluated family is `Midjourneyv5-5K` with SN34 `0.826812`; no named-family collapse was found.
20. Done: run C.2.2c DCPT L2 with `dcpt_kl_weight=0.25`. It improves locked SN34, `val_distorted`, `val_static`, `val_faces`, `val_low_quality`, and GAS-old FNR, but regresses the small `val_documents` warning slice.
21. Done: inspect document false positives/false negatives and attempt document replay repair. Repair failed and is rejected.
21a. Carry document weakness as a documented low-row-count warning unless GASBench shows document-heavy regression.
22. Done: run C.2.11 calibration at locked `(288, squish, mil_topk, layernorm, dcpt_l2)`. Gate passed with temperature `0.726509`, bias `[+0.049239, -0.049239]`, validation SN34 `0.887507`, Brier `0.025732`, ECE `0.011378`. Reliability artifacts are saved under `sn34_discriminator/artifacts/reports/c2_11_calibration_dcpt_l2_layernorm_mil_topk_288_squish*`. Next: fold or embed calibrator during Block D export.

Block D:

23. Done: export packaged candidate at locked resolution with embedded calibrator.
24. Done first pass: package preflight offline, fp32/bf16 for batch sizes `1/8`, golden logits, no-NaN/no-Inf; batch size `32` fp32 smoke passed. Batch-32 bf16 can be re-run on GPU/rental if needed because CPU bf16 is slow and not representative.
25. Done first pass: train-package parity at locked resolution passed on balanced `8` images for fp32 and bf16. fp32 max abs diff `1.67e-6`; bf16 max abs diff `0.0`.
26. Done: ZIP and manifest/report with resolution/head/tuning/calibrator metadata. ZIP size `1.1GB`, below the `5GB` gate.

Block E:

27. Done: run GASBench debug. Package/runtime passed; fresh GAS synthetic recall warning remains.
28. Done first pass (original C.2): run GASBench small with `--skip-missing`. SN34 `0.7064`, Brier `0.0691` — Brier gate failed.
28b. Done B.2.9 widening: rebuilt manifest (GAS W15+W16+W17+W18, GAS capped at 26% of fake), added taxonomy, balanced splits 8K/1K/1K per class. New champion package `image_detector_dinov3_l_mil_topk_ln_b29_balanced`.
28c. Done: E.2 small on balanced B.2.9 package. SN34 `0.8450`, Brier `0.0360`, accuracy `95.3%`, MCC `0.907`. All key failing domains improved. New E.2 champion.
28d. Done: F.1 alpha on the balanced B.2.9 package. `calibrator_alpha=0.4462`; E.2 small improved to SN34 `0.8723`, Brier `0.0296`, accuracy `96.2%`, MCC `0.924`. Current champion remains `image_detector_dinov3_l_mil_topk_ln_b29_balanced` with alpha enabled.
29. Optional: run GASBench GAS-Station-only on the new champion for fresh-GAS breakdown only.
30. Optional local option before rental: B.2.9.1 targeted repair for remaining weak domains: FakeClue-doc, FakeClue-FFPP, receipts-i2i, Nano-Banana, and fresh GAS. Otherwise proceed to user-approved Block F rental planning from the current alpha champion.

Stop:

31. Stop and report. Do not rent GPU until user explicitly approves Block F based on the report.

Block F planning after Block E:

32. Done F.1: scalar logit-shift alpha applied to the balanced B.2.9 package. Current alpha champion reference is SN34 `0.8723`, Brier `0.0296`.
33. B.2.9/F.0: data widening is now done locally. Rental data should be an extension: more GAS weeks, FakeClue-full, openFake-full, and any new GASStation weeks not yet seen.
34. F.2: first rental is DINOv3-L RSLoRA pairwise. Start `r=32, alpha=64, use_rslora=True`; MAC is primary, `mil_topk` is comparison. Train dynamic `{288,384,448}`, infer-sweep `384/448/512`, use LPT `KL=0.5`, `MSE=0.25`, Brier `0.25`, PPL/RPR patch training, AuxFFN, SCL `0.05`, deep supervision on last 4 layers, drop path `0.1`, PMM/LPT degradation, low-weight AUC loss, family/GAS-week sampler caps, raw/EMA/BEMA/SWA checkpoint race, and fresh T+bias+alpha calibration.
35. F.3A high-resolution branch: DINOv3-H+ at `512` is the preferred high-res scale candidate. Use RSLoRA r32 first, r64 only if stable; MAC primary; same LPT/PPL/deep-supervision/SCL/distortion/drop-path/checkpoint-race stack. Gate against F.2 by calibrated SN34 and Brier.
36. F.3B 7B measured branch: DINOv3-7B is allowed by SN34 rules if package/runtime/parity pass. Test `288` and `384` first, `512` only after timing smoke. Ship only if SN34 >= H+ by `0.005`, Brier <= H+, ZIP/upload viable, and full 55k runtime estimate has margin.
37. F.3C heterogeneous branch: best DINO route plus MetaCLIP2/SigLIP2/PE route, evidence-space fusion (`logit_fake - logit_real`), learned fusion weights, and fresh calibration. C-RADIOv4-H is optional F+ research only, not the primary required Expert B. Gate by Brier and SN34, not AUC.
38. F.4 mixed-size/multiview: train with resolution buckets if useful; package inference must be deterministic and freshly calibrated. Do not use arbitrary `1100`; if very high-res is tested, use `1024/1152` as research-only multiples of 16.

## 14. What Not To Do Next

Do not rent GPU before Block E passes.

Do not mainnet push before testnet week.

Do not optimize only accuracy.

Do not train on leaky splits.

Do not package uncalibrated logits.

Do not trust a model until train-package parity passes.

Do not assume GASBench private holdout equals local validation.

Do not let a research idea block the next package safety gate.

Do not borrow a recipe from NTIRE 2026 without re-gating by calibrated SN34. NTIRE optimizes ROC AUC; SN34 has Brier exponent `1.8`.

Do not assume MAC head is best because a public system used it. DINOv3 token-ranking evidence says authenticity cues can live in patch tokens. Run MAC versus MIL top-k before locking.

Do not assume GenD gives its paper-claimed lift on BitMind data. BitMind candidate data is mostly unpaired across generators.

Do not search the loss x head x tuning combinatorial space. Use sequential greedy locking.

Do not ship `488` or any non-multiple-of-16 resolution to a ViT/16 backbone.

Do not skip per-resolution recalibration when changing resolution.

Do not include `peft` in submitted package code for LayerNorm-only, LoRA, or Effort-style experiments.

Do not remove `peft` from the training environment solely because package code cannot import it. Training may use PEFT; submitted `model.py` must not import PEFT, and LoRA must be merged/exported before packaging.

Do not lock AugMix to non-canonical parameters without provenance. Start with `m=3`, `w=3`, `d=-1`; sweep `m=6` only after AugMix proves useful.

Do not make `512` mandatory. Include it in the resolution sweep and accept it only if calibrated SN34 and GASBench batched runtime pass.

Do not make multiview/TTA a V1 package default. It belongs to Block F/F+ unless runtime, determinism, calibration, and package parity pass with margin.

Do not add stateful test-time adaptation such as T2A to the first submitted package. Keep it research-only because it can break deterministic package behavior and batch-order reproducibility.

Do not add randomized preprocessing to the V1 package. Use deterministic preprocessing unless an explicit adversarial-robustness branch passes parity and calibration.

Do not add DeepSpeed, Lightning, DALI, FFCV, manual FlashAttention/xformers, or WebDataset/streaming loaders for the first C.2 package.

## 15. Current Best Baseline To Beat

Baseline ID:

- `frozen_probe_dinov3_l_block_b_candidate`

Run directory:

- `sn34_discriminator/runs/experiments/frozen_probe_dinov3_l_block_b_candidate/`

Validation:

- SN34: `0.817339`
- Brier: `0.042028`
- MCC: `0.883374`
- ECE: `0.017140`

Known weaknesses:

- GAS-Station false negatives.
- Face-swap semisynthetic false negatives.
- Hard synthetic families.
- Some real false positives.

Any next candidate must beat this or explain the tradeoff clearly.
