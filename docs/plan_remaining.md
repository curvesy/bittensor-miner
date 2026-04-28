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

Correct scoring rule:

- SN34 is not a linear weighted sum.
- Use the GASBench formula: `sn34_score = sqrt(MCC_norm * Brier_norm)`.
- `MCC_norm = clamp((MCC + 1) / 2, 0, 1) ** 1.2`.
- `Brier_norm = max(0, (0.25 - Brier) / 0.25) ** 1.8`.
- Because the Brier exponent is `1.8`, calibration is a first-class optimization target, not a cosmetic post-process.

Current Block B data:

- raw cache manifest: `30,727` rows
- strict deduped manifest: `28,883` rows
- real: `14,504`
- synthetic: `13,281`
- semisynthetic: `1,098`
- synthetic generator families: `43`
- GAS-Station weeks: `2`
- GAS-Station weeks present: `2026W15`, `2026W17`
- candidate split: `10,000` rows
- train: `3,500` real and `3,500` positive
- validation: `750` real and `750` positive
- calibration: `750` real and `750` positive
- cross-split SHA256 leakage: `0`
- cross-split pHash leakage: `0`

Current important artifacts:

- `sn34_discriminator/artifacts/manifests/block_b_cached_images_manifest_strict_deduped.parquet`
- `sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits.parquet`
- `sn34_discriminator/runs/experiments/frozen_probe_dinov3_b_block_b_candidate/`
- `sn34_discriminator/runs/experiments/frozen_probe_dinov3_l_block_b_candidate/`
- `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_l_block_b_candidate_failure_buckets.json`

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
- Done: broad cache, strict dedupe, pHash leakage fix, coverage gate pass, balanced candidate split.
- Remaining: size-safe manifest, bigger rental-grade v2 data, more GAS weeks if available, validation slice builder.

Block C: Local research and training.

- Status: started.
- Done: DINOv3-B frozen probe, DINOv3-L frozen probe, calibration, failure buckets.
- Remaining: hard-bucket sampler, forensic loss wiring, MAC/token-ranked head, GenD LayerNorm-only branch, SWA, multi-epoch DINOv3-L, validation slices, LOGO.

Block D: Package real candidate.

- Status: not done.
- Remaining: export current best or C.2 winner, embed/fold calibrator, prove train-package parity, zip, manifest.

Block E: GASBench candidate benchmarks.

- Status: not done for real DINO candidate.
- Remaining: debug, small, gasstation-only, full if safe.

Block F: Rented GPU serious training.

- Status: not started.
- Remaining: only after Blocks A.1, B.2, C.2, D, E gates.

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
- For two-class logits `z = W*x + b`, calibrated logits are `z_cal = (z + bias_calib) / T`.
- Fold with `W_new = W / T`.
- Fold with `b_new = (b + bias_calib) / T`.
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

### B.2 Gate

Do not rent GPU until:

- size-safe strict manifest exists
- bigger data report exists or explicit reason says current data is enough
- validation slices exist
- leakage is zero across all slices
- dataset audit records failed/missing sources
- manifest versioning exists

## 6. Block C.2: Stronger Local Candidate

Goal:

Beat DINOv3-L frozen probe SN34 `0.817339` with a candidate that is worth packaging.

### C.2.1 Wire Forensic Loss

Task:

- Update `train_frozen_probe.py` or create `train_image.py`.
- Add `--loss {ce_brier, forensic}`.
- Use focal loss, optional label smoothing, and Brier loss.
- Start with focal gamma `2.0`, focal alpha `0.5`, label smoothing `0.05`, Brier weight `0.25`.
- Keep `focal_alpha=0.25` as an ablation only; the first C.2 candidate uses `0.5`.
- Record exact loss composition in the train report: CE term, focal gamma, focal alpha, label smoothing, Brier weight, and final weighted loss.

Acceptance:

- Train report records loss type and loss parameters.
- Candidate compares against old CE+Brier baseline.

### C.2.1a Hierarchical Robust Augmentation

Task:

- Add a 4-level augmentation policy before the next C.2 training run.
- L1 clean: no distortion beyond normal resize/crop.
- L2 mild: 1 to 3 low-intensity operations.
- L3 moderate: 2 to 4 medium-intensity operations.
- L4 heavy: 3 to 5 high-intensity operations.
- Highest-priority operations for SN34: JPEG compression, Gaussian blur, downscale/upscale, Gaussian noise, color jitter, crop/resize.
- Use stochastic level sampling and record the chosen level per sample when debug logging is enabled.
- Keep validation and calibration clean unless explicitly building `val_distorted`.

Acceptance:

- Train report records augmentation policy version and level probabilities.
- Candidate V2 report includes per-level train/eval loss when debug sampling is enabled.
- Augmentation is disabled for calibration fitting.
- L2/L3/L4 improve distorted and GAS-Station slices without regressing clean validation by more than `0.03` SN34.

### C.2.2 Hard-Bucket Sampler

Task:

- Add `sn34_discriminator/src/sn34disc/data/hard_bucket_sampler.py`.
- Read failure parquet from DINOv3-L.
- Increase sampling weight for buckets:
  - GAS-Station false negatives
  - face-swap semisynthetic false negatives
  - hard real false positives
  - FakeClue-style synthetic/document misses
- Keep class balance stable.

Acceptance:

- Sampler report shows before/after bucket weights.
- Training still has balanced real/positive composition.

### C.2.3 MAC / Token-Ranked Head

Task:

- Extend `models/dinov3_binary.py`.
- Add a head mode:
  - CLS token
  - mean patch tokens
  - optional register token summary if present
  - top-k token-ranked patch summary by L2 norm
- Concatenate pooled features.
- Add LayerNorm and final Linear.

Acceptance:

- CLS-only and MAC head can run from same training script.
- Train report records head type.
- MAC candidate beats or is rejected against CLS-only.

### C.2.4 GenD LayerNorm-Only Local Branch

Task:

- Add a GenD-style local experiment before rented GPU.
- Use DINOv3-L as the initial backbone unless a CLIP/MetaCLIP2 branch is explicitly selected later.
- Freeze all backbone parameters by default.
- Unfreeze only LayerNorm parameters: `LayerNorm.weight` and `LayerNorm.bias` in transformer blocks and final norms.
- Use L2-normalized features before the classifier or metric head.
- Add a metric-learning option, such as ArcFace-style margin loss or supervised contrastive loss, as an experiment branch.
- Keep trainable parameter count tiny and report the percentage of trainable parameters.
- Compare against the current DINOv3-L frozen-probe baseline and the MAC/token-ranked head.

Why:

- LayerNorm-only adaptation is cheap enough for the local RTX 3070.
- It directly targets cross-generator generalization.
- It may improve semisynthetic and unseen-generator behavior without full fine-tuning.

Acceptance:

- Train report records trainable parameter count and percentage.
- Train report records whether L2-normalized features and metric loss were enabled.
- Candidate is accepted only if it beats or complements DINOv3-L frozen probe on multi-slice SN34.

### C.2.5 SWA

Task:

- Add simple SWA for heads or checkpoints.
- Average best heads from last epochs.
- Use `torch.optim.swa_utils` if compatible.

Acceptance:

- SWA candidate has separate report.
- SWA is accepted only if validation SN34 and Brier improve or stay stable.

### C.2.6 Train Candidate V2

Task:

- Train DINOv3-L candidate v2 locally.
- Use the size-safe split created in A.1.3.
- Use hard-bucket sampler.
- Use forensic loss.
- Use MAC/token-ranked head.
- Compare a GenD LayerNorm-only candidate if C.2.4 is implemented.
- Use 3 epochs initially.
- Batch size likely `4` on RTX 3070 Laptop GPU.
- Log to MLflow if A.1.5 is complete.
- Record manifest path and manifest sha256 in train report.

Acceptance:

- Candidate beats current DINOv3-L baseline on main validation SN34.
- Candidate does not regress semisynthetic FNR significantly.
- Candidate has failure-bucket report.
- Candidate uses the size-safe manifest.

### C.2.7 Multi-Slice Validation

Task:

- Add `sn34_discriminator/src/sn34disc/training/validate.py` or `evaluation/validate_slices.py`.
- Evaluate every candidate on all validation slices.
- Report MCC, Brier, SN34, ECE, real FPR, synthetic FNR, semisynthetic FNR.

Acceptance:

- Candidate must beat baseline on `val_static`.
- Candidate must beat or match baseline on `val_gas_recent`.
- No critical slice regresses by more than `0.03` SN34 unless explicitly accepted.

### C.2.8 Leave-One-Generator-Out

Task:

- Add `sn34_discriminator/src/sn34disc/evaluation/leave_one_generator_out.py`.
- Use generator-family splits to measure OOD generalization.
- If retraining per generator is too expensive locally, start with held-out-slice evaluation.

Acceptance:

- Worst generator-family score is reported.
- Worst-family SN34 >= `0.65`, or >= current baseline LOGO minus `0.05`, whichever threshold is higher.
- Worst family drives the next hard-bucket cycle.

### C.2.9 Calibration Gate

Task:

- Fit calibrator on balanced calibration split.
- Compare temperature-only vs temperature+bias.
- Reject calibration if validation or slice SN34 regresses.

Acceptance:

- Brier improves.
- ECE improves.
- SN34 does not regress materially.
- If bias calibration improves Brier but increases false positives, accept it only if full SN34 improves and slice regressions stay within threshold.
- Calibrator can be embedded or folded into package.

### C.2 Gate

Do not package until:

- candidate beats DINOv3-L baseline or gives a clear tradeoff
- multi-slice validation exists
- failure buckets are improved or understood
- calibration is accepted
- candidate has manifest hash, code hash, and run report
- worst-family LOGO gate passes when LOGO is available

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
- Runtime <= 75 percent of small timeout.
- Brier is below random baseline and not worse than local expectation by more than `0.03`.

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
- Runtime has at least 25 percent safety margin.

### E Gate

Stop and report after Block E.

Do not rent GPU automatically.

User must approve Block F spending.

## 9. Block F: Rented GPU Serious Training

Goal:

Use rented GPU only after local pipeline is correct.

Recommended minimum:

- A100 80GB for DINOv3-L full fine-tune or H+/LoRA experiments.
- Persistent storage for manifests and data.
- Snapshot data, not streaming, for pushable candidates.

Required before renting:

- Block A.1 passed.
- Block B.2 passed or explicitly accepted.
- Block C.2 produced a package-worthy candidate.
- Block D package path passed.
- Block E GASBench candidate benchmark passed.
- `sn34_discriminator/src/sn34disc/training/distributed.py` exists as a FSDP2/Accelerate scaffold, even if local training did not need it.

Candidate experiments:

- DINOv3-L full fine-tune at 224 or 288.
- DINOv3-L LoRA rank 8 or 16, training-side PEFT only, merged before export.
- DINOv3-H+ LoRA if memory/budget allow.
- GenD-style LayerNorm-only branch only if local C.2 GenD was promising or provides a useful heterogeneous error profile.
- Optional two-expert fusion only after single-expert package is stable.

Infrastructure tasks:

- Add or finalize distributed/FSDP2 training with the 2026 `torch.distributed.fsdp.fully_shard` API for multi-GPU or large-backbone runs.
- Do not start DINOv3-H+ or two-expert rented training without this scaffold.
- Log all runs with MLflow.
- Use DVC/manifest hashes.
- Track GPU cost.
- Export only merged/package-safe weights.

F Gate:

- Rented winner beats local C.2 winner by meaningful SN34 margin.
- Rented winner passes Blocks D and E again.
- Cost is recorded.
- If DINOv3-H+ or two-expert was attempted, FSDP2/Accelerate launch logs are preserved.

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

Start here:

1. Add train-package parity validator.
2. Add image-size safety filter.
3. Add calibrator embedding/folding in package export.
4. Add determinism helper.
5. Add FSDP2 scaffold stub in `training/distributed.py`; defer heavy distributed work, but do not leave the file absent.
6. Verify MLflow logging or explicitly defer.
7. Rebuild size-safe Block B manifest and split.
8. Add GAS-Station delta-pull report.
9. Add dataset failure audit CSV.
10. Add hard-bucket sampler.
11. Wire forensic loss.
12. Add MAC/token-ranked head.
13. Add GenD LayerNorm-only local branch.
14. Add SWA.
15. Train DINOv3-L candidate v2 for 3 epochs on the size-safe split.
16. Build validation slices.
17. Run multi-slice validation.
18. Run LOGO or held-out generator evaluation.
19. Recalibrate and accept/reject calibrator.
20. Package best candidate with folded or embedded calibrator.
21. Run full package preflight.
22. Run GASBench debug, small, GAS-Station-only.
23. Stop and report before rented GPU.

## 14. What Not To Do Next

Do not rent GPU before Block E passes.

Do not mainnet push before testnet week.

Do not optimize only accuracy.

Do not train on leaky splits.

Do not package uncalibrated logits.

Do not trust a model until train-package parity passes.

Do not assume GASBench private holdout equals local validation.

Do not let a research idea block the next package safety gate.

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
