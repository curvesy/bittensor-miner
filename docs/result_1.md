# Result 1 - Current Work, Results, And Next Decision

Date: 2026-04-29

Project root: `/home/sina/projects/BitMind_discriminator`

Current execution source of truth: `docs/plan_remaining.md`

Current working project: `sn34_discriminator/`

This document records what has been done so far, what the measured results are, what is locked, what is rejected for now, and what the next engineering decision should be.

## 1. Current Position

We are not ready for mainnet.

We are not ready to rent H100/A6000/A100 time for Block F full training.

We are in Block C.2 local research. The goal is to improve the current DINOv3-L frozen-probe baseline without breaking calibration, package parity, runtime, or BitMind/GASBench scoring.

The current best real local baseline remains:

- Model: DINOv3-L frozen probe
- Backbone: `facebook/dinov3-vitl16-pretrain-lvd1689m`
- Training: 1 epoch, frozen backbone, linear CLS head
- Original validation SN34: `0.817339`
- Original validation Brier: `0.042028`
- Original validation MCC: `0.883374`
- Original validation ECE: `0.017140`
- Original real FPR: `0.038667`
- Original synthetic FNR: `0.078667`
- Original semisynthetic FNR: `0.250000`
- Report: `sn34_discriminator/runs/experiments/frozen_probe_dinov3_l_block_b_candidate/train_report.json`
- Head weights: `sn34_discriminator/runs/experiments/frozen_probe_dinov3_l_block_b_candidate/frozen_probe_head.safetensors`

Important caveat:

The original `0.817339` is the best existing local baseline from the earlier train path. The newer C.2 local comparison path now uses locked `288 + squish` evaluation with per-resolution calibration. On that locked path, the same frozen head scores `0.783086`. From this point forward, local C.2 ablations should be compared against the locked-path score, not against mixed preprocessing metrics.

## 2. Ground Truth And Package Contract Already Verified

The local `bitmind-subnet` and `gasbench` repos were checked.

Current image package contract:

- Package contains `model_config.yaml`, `model.py`, and one or more `*.safetensors`.
- `model.py` exposes `load_model(weights_path, num_classes=2, **kwargs)`.
- Input is uint8 image tensor `[B, 3, H, W]`.
- Output is raw logits `[B, 2]`.
- Class `0` is real.
- Class `1` is synthetic.
- Semisynthetic maps to class `1`.
- Submitted package must not import `peft`.
- Submitted package must avoid blocked imports such as `os`, `sys`, `subprocess`, `requests`, `pickle`, `multiprocessing`, `eval`, and `exec`.
- ONNX notes are stale for this submission path.
- Safetensors is the correct package weight format.

Current SN34 scoring rule:

```text
MCC_norm   = clamp((MCC + 1) / 2, 0, 1) ** 1.2
Brier_norm = max(0, (0.25 - Brier) / 0.25) ** 1.8
sn34_score = sqrt(MCC_norm * Brier_norm)
```

This matters because Brier has exponent `1.8`. Calibration is not optional.

## 3. Early Work Completed

Project scaffold was created under `sn34_discriminator/`.

Important source directories:

- `sn34_discriminator/src/sn34disc/data/`
- `sn34_discriminator/src/sn34disc/models/`
- `sn34_discriminator/src/sn34disc/training/`
- `sn34_discriminator/src/sn34disc/evaluation/`
- `sn34_discriminator/src/sn34disc/calibration/`
- `sn34_discriminator/src/sn34disc/packaging/`
- `sn34_discriminator/src/sn34disc/benchmark/`
- `sn34_discriminator/src/sn34disc/monitoring/`
- `sn34_discriminator/src/sn34disc/verification/`

Artifact roots:

- `sn34_discriminator/artifacts/reports/`
- `sn34_discriminator/artifacts/manifests/`
- `sn34_discriminator/artifacts/benchmarks/`
- `sn34_discriminator/artifacts/packages/`
- `sn34_discriminator/artifacts/calibration/`
- `sn34_discriminator/artifacts/registries/`
- `sn34_discriminator/runs/experiments/`

Day-0 verification reports exist under `sn34_discriminator/artifacts/reports/`.

Smoke image package was built:

- `sn34_discriminator/packages/image_detector_dino_smoke/`
- `sn34_discriminator/artifacts/packages/image_detector_dino_smoke.zip`

The smoke package proved:

- Safetensors loading
- BitMind package shape
- import validation
- uint8 image input
- raw `[B, 2]` logits
- GASBench can load the package

This smoke package is not a real model and must not be pushed.

## 4. Package And Safety Tooling Completed

Package tooling exists under `sn34_discriminator/src/sn34disc/packaging/`.

Important package tools:

- `common.py`
- `validate_imports.py`
- `test_offline_package.py`
- `check_logit_parity.py`
- `export_safetensors.py`
- `render_model_config.py`
- `render_model_py.py`
- `zip_package.py`
- `package_manifest.py`
- `export_dinov3_frozen_package.py`

Important package scripts:

- `sn34_discriminator/scripts/preflight_image.sh`
- `sn34_discriminator/scripts/run_gasbench_image.sh`

Verified package safety:

- fresh import per offline package test
- socket/network blocking during offline package test
- fp32 and bf16 no-NaN/no-Inf paths
- golden logits support
- logit parity reporting
- strict import validation before zip

Remaining package safety work:

- train-to-package parity for the current real candidate
- parity again after calibrator folding
- LoRA merge parity later, only after a LoRA candidate exists

## 5. Data State

Current Block B/B.2 data status from `docs/plan_remaining.md`:

- B.2 raw cache manifest: `33,192` rows
- B.2 strict deduped manifest: `31,261` rows
- B.2 size-safe strict manifest: `31,254` rows
- real: `14,498`
- synthetic: `15,658`
- semisynthetic: `1,098`
- synthetic generator families: `43`
- GAS-Station weeks populated: `2`
- GAS-Station weeks present: `2026W15`, `2026W17`
- GAS-Station `2026W18` directory may exist but had `0` indexed files at last rebuild
- candidate split: `10,000` rows
- train: `3,500` real and `3,500` positive
- validation: `750` real and `750` positive
- calibration: `750` real and `750` positive
- cross-split SHA256 leakage: `0`
- cross-split pHash leakage: `0`

Active C.2 split:

- `sn34_discriminator/artifacts/manifests/block_b2_candidate_image_splits_size_safe.parquet`

Deprecated reproduction-only split:

- `sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits.parquet`

Current policy:

- `train_frozen_probe.py` defaults to the active size-safe split.
- Older split manifests are blocked unless `--allow-deprecated-manifest` is explicitly passed.
- The deprecation/default policy is handled by `sn34_discriminator/src/sn34disc/data/manifest_policy.py`.

## 6. Data And Manifest Code Added

Added or updated:

- `sn34_discriminator/src/sn34disc/data/manifest_policy.py`
- `sn34_discriminator/src/sn34disc/data/hard_bucket_sampler.py`
- `sn34_discriminator/src/sn34disc/data/build_validation_slices.py`
- `sn34_discriminator/src/sn34disc/data/gas_delta_pull.py`

Hard-bucket sampler result from sanity check:

- train rows: `7000`
- sampler families: `89`
- datasets: `73`
- family cap at batch size 16: max `4`
- dataset cap at batch size 16: max `4`

Interpretation:

The sampler exists and passes synthetic tests. It has not yet been selected as a locked C.2 sampler because we have not run a real sampler A/B after locking the loss/head path.

## 7. Determinism And MLflow

Determinism helper was added:

- `sn34_discriminator/src/sn34disc/training/determinism.py`

It handles:

- Python, NumPy, Torch seeds
- CUDA seed
- deterministic PyTorch algorithms
- cuDNN deterministic settings
- DataLoader generator and worker seeding
- reportable determinism config

Determinism verification exists:

- `sn34_discriminator/src/sn34disc/training/verify_determinism.py`

MLflow smoke path exists:

- `sn34_discriminator/runs/experiments/a1_5_mlflow_smoke_sqlite/train_report.json`

MLflow smoke status:

- status: `pass`
- sample metric path proved params/metrics/artifact logging
- submitted package remains free of MLflow imports

## 8. Calibrator Folding

Calibrator folding code exists:

- `sn34_discriminator/src/sn34disc/calibration/fold.py`

Current project calibrator convention:

```text
z_cal = z / T + bias_calib
```

Correct folding formula for current convention:

```text
W_new = W / T
b_new = b / T + bias_calib
```

This is different from the older audit formula `(b + bias) / T`, which only applies to a different convention.

Export code updated:

- `sn34_discriminator/src/sn34disc/packaging/export_dinov3_frozen_package.py`

Test added:

- `sn34_discriminator/tests/test_calibrator_fold.py`

Remaining work:

- export the final candidate with folded or embedded calibrator
- rerun train-package parity after folding

## 9. FSDP2 Scaffold

FSDP2 scaffold exists:

- `sn34_discriminator/src/sn34disc/training/distributed.py`

It uses the current PyTorch FSDP2 direction:

- `torch.distributed.fsdp.fully_shard`

Self-test result:

- wrote `sn34_discriminator/artifacts/reports/fsdp2_toy_selftest.json`
- skipped locally if no suitable CUDA/distributed context
- should run real 2-step backward on rental hardware

Interpretation:

The scaffold is ready enough for the future Block F rental path. We still should not rent until package/GASBench gates pass.

## 10. Model Head Work

Updated model file:

- `sn34_discriminator/src/sn34disc/models/dinov3_binary.py`

Head modes now supported:

- `cls`
- `mean_patch`
- `mac`
- `attn_pool`
- `mil_topk`

Why this matters:

The old model path used only `pooler_output` or CLS. That throws away patch-token signal. Current 2026 deepfake/AI-image detection evidence points strongly at patch tokens for local artifacts such as face-swap boundaries, compression traces, and localized synthesis defects.

Compatibility:

- Existing CLS head checkpoints still load.
- `--head-mode` was added to `train_frozen_probe.py`.

Tests:

- `sn34_discriminator/tests/test_head_modes.py`

Current head result:

- Only `cls` has been run in real C.2 ablations so far.
- `mac`, `attn_pool`, and `mil_topk` are implemented but not yet evaluated on the real DINOv3-L local split.

## 11. Training Defaults Added

Updated trainer:

- `sn34_discriminator/src/sn34disc/training/train_frozen_probe.py`

Added:

- AdamW param groups
- no weight decay on bias/norm/register params
- bf16 autocast on CUDA
- gradient clipping
- warmup/cosine LR schedule
- gradient accumulation
- DataLoader worker/pin-memory controls
- `--head-mode`
- `--loss`
- `--augmentation-level`
- `--sampler`
- locked eval checkpoint selection
- `--eval-resolution`
- `--eval-resize-strategy`
- `--skip-train-eval`

Important later fix:

The first locked-eval training run exposed a bug: calibrator fitting was inside inference mode, which broke LBFGS because gradients were disabled. That was fixed by removing inference mode around locked eval calibration.

Tests:

- `sn34_discriminator/tests/test_training_defaults.py`

## 12. Forensic Loss

Updated:

- `sn34_discriminator/src/sn34disc/training/losses.py`

Loss modes:

- `ce_brier`
- `forensic`

Forensic loss components:

- focal loss
- CE
- Brier pressure
- label smoothing

Default tested forensic settings:

- focal gamma: `2.0`
- focal alpha: `0.5`
- label smoothing: `0.05`
- Brier weight: `0.25`

Tests:

- `sn34_discriminator/tests/test_forensic_loss.py`

Real result so far:

- `forensic gamma=2.0` beats `ce_brier` under the same locked C.2 path.
- The gain is small.
- Neither trained loss variant beats the frozen reference.

## 13. Hierarchical Augmentation

Added:

- `sn34_discriminator/src/sn34disc/training/augmentations.py`

Levels:

- `off`
- `l1`
- `l2`
- `l3`
- `l4`
- `mixed`

Implemented transform groups:

- JPEG roundtrip
- resize/downscale-upscale roundtrip
- blur
- color jitter
- gaussian noise
- mild affine nudge

Trainer flag:

- `--augmentation-level {off,l1,l2,l3,l4,mixed}`

Tests:

- `sn34_discriminator/tests/test_augmentations.py`

Smoke result:

- `c2_aug_sampler_smoke` passed with DINOv3-B, `--loss forensic`, `--sampler hard_bucket`, and `--augmentation-level l2`
- report: `sn34_discriminator/runs/experiments/c2_aug_sampler_smoke/train_report.json`
- smoke score is not meaningful because validation was tiny

Real result so far:

- `forensic gamma=2.0 + L2 augmentation` scored lower than `forensic gamma=2.0` with augmentation off.
- Therefore L2 augmentation is not locked.
- Heavier augmentation should not be tried blindly before a stronger head/tuning path exists.

## 14. Resolution Sweep

Added:

- `sn34_discriminator/src/sn34disc/evaluation/resolution_sweep.py`

Supported resolutions:

- `224`
- `288`
- `384`
- `448`
- `512`

Supported resize strategies:

- `center_crop`
- `squish`
- `random_resized_crop`

Definitions:

- `squish` means direct resize to square target size, ignoring aspect ratio.
- For forensic detection, `squish` can help because it preserves full-image content instead of cropping away local traces.

Real sweep run:

- backbone: DINOv3-L
- head: frozen CLS baseline head
- manifest: active B.2 size-safe split
- split: full validation and calibration
- tested locally: `224`, `288`, `384` across all three resize strategies
- report: `sn34_discriminator/artifacts/reports/resolution_sweep_dinov3_l_b2_224_384.json`
- records: `sn34_discriminator/artifacts/reports/resolution_sweep_dinov3_l_b2_224_384/`

Results:

| Rank | Resolution | Strategy | SN34 | Brier | ECE | MCC | ms/image |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 288 | squish | 0.783086 | 0.050609 | 0.011006 | 0.868093 | 51.469 |
| 2 | 224 | squish | 0.773561 | 0.053224 | 0.019552 | 0.866975 | 29.588 |
| 3 | 384 | squish | 0.772429 | 0.053265 | 0.025751 | 0.863005 | 129.279 |
| 4 | 288 | center_crop | 0.768450 | 0.054284 | 0.028662 | 0.861483 | 52.285 |
| 5 | 224 | random_resized_crop | 0.767999 | 0.054788 | 0.021311 | 0.866864 | 29.922 |
| 6 | 224 | center_crop | 0.765749 | 0.055696 | 0.023952 | 0.870797 | 28.431 |
| 7 | 288 | random_resized_crop | 0.765484 | 0.055134 | 0.018293 | 0.861640 | 52.052 |
| 8 | 384 | random_resized_crop | 0.763863 | 0.055861 | 0.023044 | 0.865506 | 128.262 |
| 9 | 384 | center_crop | 0.760381 | 0.056392 | 0.020721 | 0.858972 | 127.318 |

Current lock:

- local C.2 evaluation path is `288 + squish`

Why `448/512` were not run locally:

- `384 + squish` was slower than `288 + squish` by about `2.5x`.
- `384 + squish` also scored worse than `288 + squish`.
- On the laptop RTX 3070, more local time on `448/512` is not the best use of compute.

Current plan:

- Keep `448/512` in the plan for rental-GPU verification.
- Do not make `448/512` the local default.
- If later H100/A6000 testing shows a real gain and GASBench runtime remains safe, reopen high resolution.

Additional resize diagnostic on 2026-04-30:

- Added `letterbox` resize strategy to `sn34_discriminator/src/sn34disc/evaluation/resolution_sweep.py`.
- Added `letterbox` as an accepted locked eval strategy in `train_frozen_probe.py`.
- Added test coverage in `sn34_discriminator/tests/test_resolution_sweep.py`.
- Created visual comparison: `sn34_discriminator/artifacts/reports/resize_debug_first_val.png`.

What the image comparison showed:

- `center_crop` can remove content.
- `squish` keeps the whole image but changes object geometry/aspect ratio.
- `letterbox` keeps content and aspect ratio but adds gray padding.

Focused frozen-reference sweep:

- report: `sn34_discriminator/artifacts/reports/resolution_sweep_dinov3_l_b2_letterbox_256_336.json`

| Resolution | Strategy | SN34 | Brier | ECE | MCC | Semisynthetic FNR | ms/image |
|---:|---|---:|---:|---:|---:|---:|---:|
| 320 | squish | 0.785556 | 0.049819 | 0.021333 | 0.866818 | 0.255814 | 94.777 |
| 288 | squish | 0.783086 | 0.050609 | 0.011006 | 0.868093 | 0.302326 | 77.315 |
| 336 | squish | 0.783052 | 0.050341 | 0.019578 | 0.864197 | 0.255814 | 105.734 |
| 256 | squish | 0.779177 | 0.051337 | 0.020313 | 0.862759 | 0.279070 | 62.899 |
| 320 | letterbox | 0.770551 | 0.054056 | 0.019558 | 0.866716 | 0.209302 | 95.258 |
| 288 | letterbox | 0.768490 | 0.054451 | 0.023326 | 0.864028 | 0.209302 | 77.223 |
| 336 | letterbox | 0.768473 | 0.054180 | 0.027281 | 0.860093 | 0.209302 | 105.848 |
| 256 | letterbox | 0.760614 | 0.056122 | 0.028606 | 0.856049 | 0.232558 | 63.251 |

Focused current-candidate sweep:

- candidate: `mil_topk + forensic gamma=2.0 + hard_bucket`
- report: `sn34_discriminator/artifacts/reports/resolution_sweep_mil_topk_hardbucket_288_320.json`

| Resolution | Strategy | SN34 | Brier | ECE | MCC | Semisynthetic FNR | ms/image |
|---:|---|---:|---:|---:|---:|---:|---:|
| 288 | squish | 0.804909 | 0.044615 | 0.018436 | 0.870674 | 0.279070 | 77.818 |
| 320 | squish | 0.804406 | 0.044475 | 0.023144 | 0.866818 | 0.348837 | 96.530 |

Decision:

- Do not change the current candidate lock from `288 + squish` to `320 + squish`.
- `320 + squish` slightly helps the old frozen CLS reference, but it does not beat `288 + squish` on the actual current best candidate.
- `letterbox` is useful diagnostically but is not a winner for SN34 in this sweep.

## 15. Locked-Eval Trainer

After the resolution sweep, `train_frozen_probe.py` was updated so C.2 training can select checkpoints using the locked C.2 eval path.

New flags:

```text
--eval-resolution 288
--eval-resize-strategy squish
--skip-train-eval
```

Why this matters:

Before this, the trainer could pick a checkpoint based on the backbone processor's default image path, while the actual C.2 comparison used `288 + squish`. That would make the ablations inconsistent.

Now the trainer can:

- train normally
- evaluate at locked `288 + squish`
- fit a calibrator on the calibration split
- select best checkpoint by calibrated locked-eval SN34
- write locked-eval records to `best_val_records.parquet` and `best_calibration_records.parquet`

## 16. Real C.2 Ablation Results So Far

All loss/augmentation rows below use:

- model: DINOv3-L
- local locked eval: `288 + squish`
- per-run calibration on the calibration split
- active size-safe B.2 split
- 1 local epoch

Reference:

| Run | SN34 | Brier | ECE | MCC | Result |
|---|---:|---:|---:|---:|---|
| frozen reference at `288 + squish` | 0.783086 | 0.050609 | 0.011006 | 0.868093 | current locked-path baseline |

Training ablations:

| Run | SN34 | Brier | ECE | MCC | Result |
|---|---:|---:|---:|---:|---|
| `ce_brier`, augmentation off | 0.724288 | 0.063709 | 0.023752 | 0.816235 | rejected vs frozen reference |
| `forensic gamma=2.0`, augmentation off | 0.729064 | 0.062719 | 0.019855 | 0.821687 | best trained branch so far, but still below reference |
| `forensic gamma=1.5`, augmentation off | 0.728241 | 0.062766 | 0.018507 | 0.818958 | slightly worse than gamma 2.0 |
| `forensic gamma=2.0`, L2 augmentation | 0.726641 | 0.063309 | 0.016725 | 0.820211 | rejected vs forensic without augmentation |

Reports:

- `sn34_discriminator/runs/experiments/c2_loss_ce_brier_cls_eval288_squish/train_report.json`
- `sn34_discriminator/runs/experiments/c2_loss_forensic_g20_cls_eval288_squish/train_report.json`
- `sn34_discriminator/runs/experiments/c2_loss_forensic_g15_cls_eval288_squish/train_report.json`
- `sn34_discriminator/runs/experiments/c2_loss_forensic_g20_augl2_cls_eval288_squish/train_report.json`

Interpretation:

- `forensic gamma=2.0` is better than `ce_brier` in this setup.
- `gamma=2.0` is slightly better than `gamma=1.5`.
- `L2` augmentation did not help.
- None of the 1-epoch trained local variants beat the frozen reference.

Head-mode ablations:

All rows below use `loss=forensic`, `gamma=2.0`, `augmentation=off`, `sampler=none`, `eval=288+squish`.

| Run | SN34 | Brier | ECE | MCC | Semisynthetic FNR | Result |
|---|---:|---:|---:|---:|---:|---|
| frozen reference at `288 + squish` | 0.783086 | 0.050609 | 0.011006 | 0.868093 | 0.302326 | baseline |
| `cls` | 0.729064 | 0.062719 | 0.019855 | 0.821687 | 0.674419 | rejected |
| `mac` | 0.791637 | 0.048763 | 0.023958 | 0.876094 | 0.418605 | beats reference |
| `attn_pool` | 0.783420 | 0.050228 | 0.016241 | 0.864077 | 0.302326 | barely beats reference, loses to MAC |
| `mil_topk` | 0.793129 | 0.048444 | 0.019347 | 0.877533 | 0.395349 | current best local C.2 head |

Head reports:

- `sn34_discriminator/runs/experiments/c2_head_mac_forensic_g20_eval288_squish/train_report.json`
- `sn34_discriminator/runs/experiments/c2_head_attn_pool_forensic_g20_eval288_squish/train_report.json`
- `sn34_discriminator/runs/experiments/c2_head_mil_topk_forensic_g20_eval288_squish/train_report.json`

Head interpretation:

- Patch-aware heads are useful in this project.
- `mac` and `mil_topk` both beat the locked frozen reference.
- `mil_topk` is the current best by calibrated SN34, Brier, and MCC.
- `attn_pool` improves calibration/ECE versus MAC but does not beat MAC or MIL on SN34.
- `mil_topk` still has worse semisynthetic FNR than the frozen reference, so the next sampler/tuning work should watch semisynthetic failures closely.

Sampler A/B on the best head:

All rows below use `head_mode=mil_topk`, `loss=forensic`, `gamma=2.0`, `augmentation=off`, `eval=288+squish`.

| Run | SN34 | Brier | ECE | MCC | Real FPR | Synthetic FNR | Semisynthetic FNR | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| sampler off | 0.793129 | 0.048444 | 0.019347 | 0.877533 | 0.050667 | 0.072000 | 0.395349 | previous best |
| `hard_bucket` | 0.804909 | 0.044615 | 0.018436 | 0.870674 | 0.062667 | 0.066667 | 0.279070 | current best local C.2 candidate |

Sampler report:

- `sn34_discriminator/runs/experiments/c2_head_mil_topk_forensic_g20_hardbucket_eval288_squish/train_report.json`

Sampler summary:

- train rows: `7000`
- weighted rows: `237`
- families: `89`
- datasets: `73`
- max family per batch: `1`
- max dataset per batch: `1`
- hard weight mean: `1.017971`
- hard weight max: `2.5`

Sampler interpretation:

- Hard-bucket sampling improves SN34 from `0.793129` to `0.804909`.
- Brier improves from `0.048444` to `0.044615`.
- Semisynthetic FNR improves from `0.395349` to `0.279070`, which is also better than the frozen reference semisynthetic FNR `0.302326`.
- Synthetic FNR improves from `0.072000` to `0.066667`.
- Real FPR worsens from `0.050667` to `0.062667`.
- MCC drops from `0.877533` to `0.870674`, so this is not a pure classification gain.
- The SN34 gain is mostly from better Brier/calibration and fewer synthetic/semisynthetic misses.
- Current decision: lock `hard_bucket` for the local C.2 path, but watch real FPR and MCC in multi-slice validation.

## 17. Tests Currently Present

Current test files:

- `sn34_discriminator/tests/test_augmentations.py`
- `sn34_discriminator/tests/test_calibrator_fold.py`
- `sn34_discriminator/tests/test_forensic_loss.py`
- `sn34_discriminator/tests/test_hard_bucket_sampler.py`
- `sn34_discriminator/tests/test_head_modes.py`
- `sn34_discriminator/tests/test_manifest_policy.py`
- `sn34_discriminator/tests/test_resolution_sweep.py`
- `sn34_discriminator/tests/test_training_defaults.py`

Recent verification:

- `compileall` passed after trainer/resolution edits.
- focused pytest passed: `24 passed` before ablations.
- focused pytest passed: `7 passed` after the calibrator fix.

Known warning:

- Some tests call Pillow `Image.getdata()`, which raises a deprecation warning for Pillow 14 in 2027. It does not affect current correctness.

## 18. What Is Locked

Locked for local C.2:

- Active manifest: `block_b2_candidate_image_splits_size_safe.parquet`
- Local eval resolution: `288`
- Local resize strategy: `squish`
- Per-resolution calibration: required
- Local high-res policy: defer `448/512` to rental-GPU verification
- Current best trained loss branch: `forensic gamma=2.0`, augmentation off
- Current best head mode: `mil_topk`
- Current best sampler: `hard_bucket`

Locked as current best baseline:

- frozen DINOv3-L CLS head remains the historical baseline to beat
- locked-path frozen score: `0.783086`
- original train report score: `0.817339`
- current best local C.2 score: `0.804909` from `mil_topk + forensic gamma=2.0 + hard_bucket`

## 19. What Is Rejected Or Not Locked

Rejected for now:

- local `384` as default, because it is slower and worse than `288`
- local `448/512` spending on this laptop, because `384` already failed the local tradeoff
- L2 augmentation as a locked policy, because it reduced SN34 vs forensic without augmentation
- `cls` trained head as a candidate, because it is far below the frozen reference
- `attn_pool` as the head winner, because it barely beats the reference and loses clearly to `mac` and `mil_topk`
- sampler off as the current local winner, because `hard_bucket` improves SN34, Brier, synthetic FNR, and semisynthetic FNR

Not locked yet:

- focal gamma, because gamma `1.0` was not run
- LayerNorm-only tuning
- SWA/EMA
- package export for real candidate
- GASBench on real candidate

## 20. Why The Next Step Is Not Heavier Augmentation

The first real augmentation ablation was:

```text
forensic gamma=2.0 + L2 augmentation
```

It scored:

```text
SN34 = 0.726641
```

The same loss without augmentation scored:

```text
SN34 = 0.729064
```

That means L2 augmentation lowered the decision metric. It did improve ECE somewhat, but SN34 still fell because Brier/MCC tradeoff did not improve enough.

Heavier augmentation like `L3`, `L4`, `mixed`, AugMix, or pairwise distortion would add more distortion pressure and more compute. Since mild L2 already regressed on the current CLS frozen-head path, heavier augmentation is more likely to train robustness at the cost of clean validation SN34 unless the model head/tuning path can actually use that signal.

So the correct interpretation is:

- augmentation code is useful and should stay
- augmentation is not locked yet
- do not keep spending local time increasing distortion strength on the same weak CLS setup
- revisit augmentation after a stronger patch-aware head or tuning mode exists

## 21. Why C.2.1 Is Still Unresolved

C.2.1 is the forensic loss gamma sweep.

We tested:

- gamma `2.0`
- gamma `1.5`

We did not test:

- gamma `1.0`

Current result:

- gamma `2.0` is best so far
- gamma `1.5` is very close
- both are far below the frozen reference

This means C.2.1 is not truly locked. But gamma `1.0` is probably a low-value run because:

- gamma `2.0` already only gives a small gain over CE+Brier
- gamma `1.5` did not beat gamma `2.0`
- the major failure is not fine-tuning the focal exponent; it is that CLS-only 1-epoch head training is not beating the frozen reference

If we want strict checklist completeness, run gamma `1.0`.

If we want the highest expected improvement per local GPU hour, move to head-mode ablations.

## 22. Why Head-Mode Ablations Were Higher Upside

Earlier real C.2 ablations used:

```text
head_mode = cls
```

CLS is a global summary token. It can work well for broad image-level cues, but it can dilute local artifacts.

The main weak spot in the baseline is local-artifact behavior:

- semisynthetic FNR is still high
- face-swap and local edit artifacts are likely concentrated in patches
- GAS/fake generation traces can be local or texture-like

The new head modes were designed to test patch-token signal:

- `mean_patch`: average patch tokens
- `mac`: combine CLS/register/patch summary style signal
- `attn_pool`: learn which patch tokens matter
- `mil_topk`: focus on the most suspicious patch tokens

Why this is more important than more augmentation:

- augmentation changes the input distribution
- head modes change whether the model can see and use local forensic evidence
- if CLS cannot use localized traces, adding more distorted examples will not fix the bottleneck
- patch-aware heads directly target the failure mode

Completed order:

1. Keep locked eval: `288 + squish`.
2. Keep loss simple: use `forensic gamma=2.0` or even `ce_brier` as control.
3. Run head-mode A/B: `mac`, `attn_pool`, `mil_topk`.
4. Compare to frozen `288 + squish` reference `0.783086`.
5. Lock the best current head: `mil_topk`.

## 23. Recommended Next Execution

Best next run now:

```text
C.2.5 GenD LayerNorm-only A/B on the current best local configuration
```

Recommended branch:

```text
head_mode=mil_topk
loss=forensic
gamma=2.0
augmentation=off
sampler=hard_bucket
eval_resolution=288
eval_resize_strategy=squish
tuning_mode=layernorm
```

Reason:

- `mil_topk + hard_bucket` is now the best local C.2 configuration.
- The next unresolved high-value lever is tuning mode: frozen head only vs LayerNorm-only.
- LayerNorm-only can adapt a small number of backbone parameters without the cost/risk of full fine-tuning.
- Acceptance must be strict: keep only if calibrated SN34 and Brier improve or stay stable, and real FPR does not worsen materially.

Optional checklist-only run:

```text
forensic gamma=1.0
```

Reason:

- completes C.2.1.
- expected value is lower than head-mode A/B based on current gamma `2.0` vs `1.5` results.

## 24. Current Block Status

Block A:

- Mostly complete.
- Remaining package-critical work: train-package parity and final candidate calibrator embedding/folding.

Block B/B.2:

- Local candidate grade is usable.
- Rental-grade data widening still has leftovers: more GAS weeks if available, audit cleanup, DVC/manifest tracking.

Block C.2:

- Resolution sweep implemented and local path locked.
- Forensic loss implemented and partially swept.
- Augmentation implemented and first real L2 ablation rejected.
- Hard sampler implemented and locked by real A/B.
- Head modes implemented and real A/B completed.
- Current best head is `mil_topk`.
- Current best local C.2 config is `mil_topk + forensic gamma=2.0 + hard_bucket + 288/squish`.
- GenD, SWA/EMA, LOGO, and multi-slice candidate validation are not done.

Block D:

- Real candidate package not done.

Block E:

- Real candidate GASBench not done.

Block F:

- Rented GPU not approved and should remain blocked until Block E passes.

## 25. Do Not Forget

- Do not push mainnet.
- Do not rent GPU until Block E passes or the user explicitly approves a rental branch.
- Do not compare metrics across different preprocessing paths.
- Do not lock augmentation from smoke results.
- Do not trust AUC-only external recipes unless SN34, Brier, ECE, and runtime pass locally.
- Do not package without calibrator folding/embedding and parity.
- Do not use `488` for ViT/16.
- Recalibrate whenever resolution, head mode, tuning mode, or package preprocessing changes.

## 26. 2026 Research Audit Added To Plan

Question:

```text
Do we use DINOv3-L on rented GPU, and what from docs/whatismiss.md changes the next plan?
```

Answer:

- Yes, DINOv3-L remains the first serious rented-GPU backbone.
- H100/A6000/A100 rental helps training speed, batch size, high-resolution debug, LoRA, and full fine-tune feasibility.
- Rental VRAM does not remove package inference, ZIP size, train-package parity, calibration, or GASBench runtime gates.
- DINOv3-H/large, MetaCLIP2, dynamic resolution, deep supervision, SCL, drop-path, and multi-expert fusion stay Block F/F+ ideas after DINOv3-L is package-safe. A 7B-class DINOv3 route is a ceiling experiment only.

Plan updates made from the `whatismiss.md` audit:

- `docs/plan_remaining.md`: added current local C.2 lock and current best candidate `SN34=0.804909`; added `arXiv:2604.24163` as a verified 2026 deepfake-detection reference; made C.2.5 LayerNorm-only the immediate next run on the exact current best config; clarified `448/512`, mixed inference, dynamic resolution, deep supervision, SCL, and drop-path as rental/late experiments, not local blockers.
- `docs/how_todos.md`: updated the practical execution order so the next step is LayerNorm-only on `DINOv3-L + 288/squish + mil_topk + forensic gamma=2.0 + hard_bucket + augmentation=off`.
- `docs/architecture_final.md`: aligned architecture policy with the current local locks and first-rental DINOv3-L policy.

Research interpretation:

- GenD/LayerNorm-only is the best next compute-efficient adaptation test because it targets cross-generator generalization without full fine-tuning.
- JPEG/degradation-heavy augmentation is a better later augmentation retry than generic stronger L3/L4 augmentation, because the first L2 run regressed and 2026 robust-detection evidence emphasizes realistic post-processing.
- Replay/harmonic-replay ideas belong in Block I/B.2 refresh policy: when new GAS weeks are added, keep older diverse generator families in the mix instead of training newest-only.
- Mixed full-image/crop inference is useful as a ceiling diagnostic, but it is not a first package default unless runtime and parity pass.

## 27. C.2.5 LayerNorm-Only / GenD-Style Tuning

Implementation:

- Added `TUNING_MODES = ("frozen", "layernorm", "frozen_with_metric_head")` in `sn34_discriminator/src/sn34disc/models/dinov3_binary.py`.
- Added `--tuning-mode` to `sn34_discriminator/src/sn34disc/training/train_frozen_probe.py`.
- For `tuning_mode=layernorm`, the trainer freezes the backbone, unfreezes only backbone `nn.LayerNorm` parameters plus the classifier head, and L2-normalizes features before the head.
- The optimizer now uses all trainable model parameters, not only `model.head`, so LayerNorm deltas actually update.
- The trainer now saves `trainable_params.safetensors` containing head weights plus LayerNorm deltas.
- Added `sn34_discriminator/tests/test_tuning_modes.py`.

Verification:

- Focused tests: `17 passed`.
- Full tests: `35 passed`.
- DINOv3-B LayerNorm smoke passed.
- DINOv3-L LayerNorm smoke passed and confirmed local VRAM safety.

Smoke trainable parameter counts:

| Model | Trainable params | Total params | Trainable % |
|---|---:|---:|---:|
| DINOv3-B smoke | 44,549 | 85,666,565 | 0.0520% |
| DINOv3-L smoke | 108,549 | 303,137,797 | 0.0358% |

Real C.2.5 run:

```text
model=DINOv3-L
eval=288+squish
head_mode=mil_topk
loss=forensic
focal_gamma=2.0
sampler=hard_bucket
augmentation=off
tuning_mode=layernorm
batch_size=2
grad_accum_steps=8
epochs=1
```

Report:

```text
sn34_discriminator/runs/experiments/c2_layernorm_mil_topk_forensic_g20_hardbucket_eval288_squish/train_report.json
```

Result:

| Candidate | SN34 | Brier | ECE | MCC | Real FPR | Synthetic FNR | Semisynthetic FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| previous best: frozen + mil_topk + hard_bucket | 0.804909 | 0.044615 | 0.018436 | 0.870674 | 0.062667 | 0.066667 | 0.279070 |
| new best: LayerNorm + mil_topk + hard_bucket | 0.885354 | 0.026131 | 0.011156 | 0.926687 | 0.033333 | 0.040000 | 0.000000 |

Decision:

- Lock `tuning_mode=layernorm` as the current C.2 winner.
- This candidate clears the local C.2 target SN34 `0.85` on the locked size-safe validation path.
- Do not package yet. The next gate is multi-slice validation plus LOGO/held-out-family evaluation, because a single balanced validation split can still hide weak GAS, real-FPR, document, face, or low-quality slices.

## 28. Start-Docs Research Integration

Docs reviewed:

- `docs/start.md`
- `docs/start_1.md`
- `docs/start_2.md`

Plan updates made:

- `docs/plan_remaining.md`: added B.2 generator/deepfake-type taxonomy, C.2 DCPT-style degradation-consistency fallback, C.2 FGTS/Fisher token-selection A/B, C.2 failure-directed decision map, and Block F/F+ multiview/high-resolution/LoRA/PE/MetaCLIP2 experiment placement.
- `docs/architecture_final.md`: added the failure-directed architecture rule, FGTS as an A/B against `mil_topk`, manifest taxonomy, Block F multiview/TTA and LoRA guardrails, and PE/Perception Encoder as a heterogeneous OOD branch.
- `docs/how_todos.md`: added `generator_family_type` and `deepfake_type` to the manifest minimum and documented the taxonomy values.

Important decisions:

- Multiview/TTA is useful, but it is Block F/F+ first. It is not a V1 package default until runtime, determinism, calibration, and parity pass.
- FGTS is useful, but it does not replace `mil_topk` yet. It becomes an A/B if C.2.9/C.2.10 expose patch-token or OOD-generator weakness.
- DCPT/pairwise degradation consistency is useful, but it is triggered by a `val_distorted` or low-quality slice failure. It is preferred over random heavy augmentation because it is training-only and adds no package inference cost.
- PE/MetaCLIP2 are useful heterogeneous OOD branches, but they belong after the single DINOv3-L package path is safe.
- LoRA, dynamic resolution, deep supervision, SCL, drop-path, high resolution, and DINOv3-H/7B are Block F experiments with strict LOGO/Brier/package gates.
- T2A/stateful test-time adaptation and randomized preprocessing are research-only for now because they can break deterministic package behavior and calibration.

Historical note:

- At this point in the work, the next step was C.2.9 and C.2.10.
- Those are now complete; the current next step is Block D package export with folded/embedded C.2.11 calibrator.

## 29. C.2.9 Multi-Slice Validation

Implementation:

- Added `sn34_discriminator/src/sn34disc/evaluation/multislice_eval.py`.
- The evaluator loads `trainable_params.safetensors`, so LayerNorm deltas are evaluated correctly.
- It fits one calibrator on the active calibration split and applies that same calibrator to all validation slices.
- It evaluates slices at locked `288 + squish`.
- It writes per-slice records under `sn34_discriminator/artifacts/reports/multislice_layernorm_mil_topk_288_squish/`.

Verification:

- `compileall` passed for `multislice_eval.py`.
- Focused tests passed: `8 passed`.
- Smoke multi-slice run passed with capped rows.

Full C.2.9 report:

```text
sn34_discriminator/artifacts/reports/multislice_layernorm_mil_topk_288_squish.json
```

Calibrator fitted for the full multi-slice run:

```text
temperature = 0.689437747001648
bias = [-0.07949697226285934, 0.07949698716402054]
calibration SN34 = 0.885171
calibration Brier = 0.026598
calibration ECE = 0.008567
```

Results:

| Slice | Rows | SN34 | Brier | ECE | MCC | Real FPR | Synthetic FNR | Semisynthetic FNR | Bootstrap p2.5 | Bootstrap p97.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val_static | 1500 | 0.898166 | 0.022842 | 0.016921 | 0.930670 | 0.033333 | 0.036000 | 0.023256 | 0.874036 | 0.920414 |
| val_distorted | 1500 | 0.795564 | 0.047416 | 0.023005 | 0.872795 | 0.042667 | 0.085333 | 0.046512 | 0.760385 | 0.827780 |
| val_faces | 425 | 0.877520 | 0.022089 | 0.050668 | 0.848074 | 0.031169 | 0.025000 | 0.025000 | 0.818849 | 0.928313 |
| val_low_quality | 298 | 0.896858 | 0.020367 | 0.031845 | 0.894939 | 0.024194 | 0.060000 | 0.025641 | 0.838790 | 0.948471 |
| val_documents | 84 | 0.727854 | 0.056538 | 0.083967 | 0.730297 | 0.055556 | 0.166667 | 0.000000 | 0.574760 | 0.875091 |
| val_gas_old | 334 | 0.589609 | 0.029353 | 0.053020 | 0.000000 | n/a | 0.050898 | n/a | 0.555274 | 0.620188 |
| val_semisynthetic | 43 | 0.632615 | 0.011400 | 0.041741 | 0.000000 | n/a | 0.023256 | 0.023256 | 0.585680 | 0.657127 |

Slice-count caveats:

- `val_gas_old` is positive-only, so MCC/SN34 are not fully meaningful; use synthetic FNR as the primary signal there.
- `val_semisynthetic` is positive-only and only `43` rows; use semisynthetic FNR as the primary signal there.
- `val_documents` has only `84` rows and is heavily real-skewed; treat it as a warning slice, not a final rejection by itself.

Gate interpretation:

- Pass: `val_static` is strong and clearly above the old baseline.
- Pass: face slice is strong enough, with low semisynthetic FNR.
- Pass: low-quality slice is strong.
- Borderline/fail: distorted slice drops to SN34 `0.795564` and real FPR `0.042667`, so robustness under synthetic distortions is not yet clean.
- Borderline/fail: GAS-old synthetic FNR is `0.050898`, slightly above the `0.05` target.
- Warning: documents show weak SN34 and high ECE, but row count is small.

Decision:

- Do not package yet.
- Next still run C.2.10 LOGO or held-out-family evaluation to check OOD generator risk.
- If LOGO is acceptable, the most targeted fix is C.2.2c DCPT-style degradation consistency, because the main confirmed weakness is distorted/degraded robustness and DCPT adds no inference overhead.

## 30. C.2.10 Held-Out-Family Evaluation

Implementation:

- Added `sn34_discriminator/src/sn34disc/evaluation/heldout_family_eval.py`.
- This first version is approximate held-out-family evaluation, not true LOGO retraining.
- It reuses calibrated `val_static` records from C.2.9 and joins them back to the active manifest.
- For each positive generator family with enough rows, it evaluates that family against the full real validation pool.
- This answers: "If this one fake family is the only fake family at validation time, can the current model still separate it from real images?"

Report:

```text
sn34_discriminator/artifacts/reports/heldout_family_layernorm_mil_topk_288_squish.json
```

Run summary:

```text
families evaluated = 5
real pool rows = 750
positive pool rows = 750
minimum positive rows per family = 20
```

Results:

| Family | Positive rows | SN34 vs all real | Brier | MCC | Family FNR | Real FPR |
|---|---:|---:|---:|---:|---:|---:|
| Midjourneyv5-5K | 22 | 0.826812 | 0.022010 | 0.672668 | 0.000000 | 0.033333 |
| face-swap | 28 | 0.839583 | 0.021892 | 0.714627 | 0.000000 | 0.033333 |
| Synthetic-Dog-Images | 35 | 0.851268 | 0.021575 | 0.750925 | 0.000000 | 0.033333 |
| unknown | 458 | 0.887113 | 0.024919 | 0.917475 | 0.048035 | 0.033333 |
| Flux.2 | 118 | 0.893335 | 0.020793 | 0.887793 | 0.008475 | 0.033333 |

Real-domain warnings:

| Real dataset | Real rows | Real FPR | SN34 vs all positives |
|---|---:|---:|---:|
| Aslan-mingye-OCR-Quality | 45 | 0.066667 | 0.835599 |
| FaceDisguiseDatabase-image | 106 | 0.056604 | 0.867749 |
| flickr30k | 39 | 0.025641 | 0.845250 |

Interpretation:

- Approximate held-out-family gate passes the numeric LOGO floor: worst evaluated family SN34 is `0.826812`, above the `0.65` threshold.
- Named-family FNR is good in this approximation: Midjourney, face-swap, Synthetic-Dog, and Flux.2 are not missed badly.
- The active manifest is still weak for true LOGO because only 5 families have at least 20 positive validation rows and many GAS positives are `unknown`.
- The bigger visible risk remains degradation/distortion robustness from C.2.9, not obvious named-family collapse from C.2.10.

Decision:

- Do not run expensive true LOGO retraining yet.
- Treat B.2 generator taxonomy as important before Block F: reduce `unknown` generator-family ambiguity where possible.
- Next targeted model fix should be C.2.2c DCPT-style degradation consistency, because C.2.9 showed distorted degradation weakness and C.2.10 did not show a worse OOD-family failure.

## 31. C.2.2c DCPT-Style Degradation Consistency

Implementation:

- Added `symmetric_kl_from_logits()` in `sn34_discriminator/src/sn34disc/training/losses.py`.
- Added `--dcpt-level` and `--dcpt-kl-weight` to `sn34_discriminator/src/sn34disc/training/train_frozen_probe.py`.
- The dataloader can now emit two deterministic views per sample:
  - normal training view
  - degraded DCPT view
- Training loss with DCPT:

```text
0.5 * supervised_loss(clean)
+ 0.5 * supervised_loss(degraded)
+ dcpt_kl_weight * symmetric_KL(logits_clean, logits_degraded)
```

Package impact:

- No package inference change.
- No extra runtime at inference.
- DCPT is training-only.

Verification:

- `compileall` passed.
- Focused tests passed: `9 passed`.
- DINOv3-B DCPT smoke passed.
- Smoke report: `sn34_discriminator/runs/experiments/c2_dcpt_smoke_dinov3_b/train_report.json`
- Smoke report logged `loss_dcpt_supervised`, `loss_dcpt_kl`, and `loss_dcpt_brier`.

Real DCPT run:

```text
model=DINOv3-L
eval=288+squish
head_mode=mil_topk
tuning_mode=layernorm
loss=forensic
focal_gamma=2.0
sampler=hard_bucket
augmentation=off
dcpt_level=l2
dcpt_kl_weight=0.25
batch_size=2
grad_accum_steps=8
epochs=1
```

Report:

```text
sn34_discriminator/runs/experiments/c2_dcpt_l2_layernorm_mil_topk_forensic_g20_hardbucket_eval288_squish/train_report.json
```

Locked validation result:

| Candidate | SN34 | Brier | ECE | MCC | Real FPR | Synthetic FNR | Semisynthetic FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| previous LayerNorm winner | 0.885354 | 0.026131 | 0.011156 | 0.926687 | 0.033333 | 0.040000 | 0.000000 |
| DCPT L2 LayerNorm | 0.887507 | 0.025732 | 0.011378 | 0.929341 | 0.033333 | 0.037333 | 0.046512 |

DCPT calibrator:

```text
temperature = 0.7265092134475708
bias = [0.04923863708972931, -0.0492386631667614]
```

DCPT multi-slice report:

```text
sn34_discriminator/artifacts/reports/multislice_dcpt_l2_layernorm_mil_topk_288_squish.json
```

Slice comparison versus previous LayerNorm winner:

| Slice | Previous SN34 | DCPT SN34 | Delta | Previous Brier | DCPT Brier | Previous syn FNR | DCPT syn FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| val_static | 0.898166 | 0.907072 | +0.008905 | 0.022842 | 0.021287 | 0.036000 | 0.024000 |
| val_distorted | 0.795564 | 0.830044 | +0.034480 | 0.047416 | 0.039579 | 0.085333 | 0.058667 |
| val_faces | 0.877520 | 0.885133 | +0.007613 | 0.022089 | 0.021144 | 0.025000 | 0.000000 |
| val_low_quality | 0.896858 | 0.912654 | +0.015796 | 0.020367 | 0.017638 | 0.060000 | 0.060000 |
| val_gas_old | 0.589609 | 0.617258 | +0.027649 | 0.029353 | 0.017827 | 0.050898 | 0.023952 |
| val_semisynthetic | 0.632615 | 0.623115 | -0.009500 | 0.011400 | 0.015378 | 0.023256 | 0.000000 |
| val_documents | 0.727854 | 0.595807 | -0.132046 | 0.056538 | 0.085566 | 0.166667 | 0.250000 |

Held-out-family report:

```text
sn34_discriminator/artifacts/reports/heldout_family_dcpt_l2_layernorm_mil_topk_288_squish.json
```

Held-out-family result:

| Family | Positive rows | SN34 | Brier | MCC | FNR |
|---|---:|---:|---:|---:|---:|
| Midjourneyv5-5K | 22 | 0.824800 | 0.022626 | 0.672668 | 0.000000 |
| face-swap | 28 | 0.836067 | 0.022953 | 0.714627 | 0.000000 |
| Synthetic-Dog-Images | 35 | 0.849040 | 0.022239 | 0.750925 | 0.000000 |
| Flux.2 | 118 | 0.896016 | 0.020460 | 0.893123 | 0.000000 |
| unknown | 458 | 0.897988 | 0.022989 | 0.931915 | 0.030568 |

Decision:

- DCPT L2 is better than the previous LayerNorm winner on the main locked score and on the targeted distorted slice.
- DCPT also improves GAS-old FNR from `0.050898` to `0.023952`.
- DCPT hurts the small document warning slice badly. The document slice has only `84` rows and is skewed toward real images, so do not reject DCPT solely on this, but document robustness needs a targeted follow-up before package.
- Current best candidate becomes `DINOv3-L + 288/squish + mil_topk + layernorm + forensic gamma=2.0 + hard_bucket + DCPT L2`.
- Next best step: inspect document false positives/false negatives, then decide whether to add document replay/calibration or proceed to package parity with document warning noted.

Document-slice inspection:

- `val_documents` has `84` rows.
- DCPT makes `10` mistakes: `7` real false positives and `3` synthetic false negatives.
- Mistakes by dataset:
  - `Aslan-mingye-OCR-Quality`: `4` real false positives out of `45` rows.
  - `large-receipt-image-dataset-SRD`: `3` real false positives out of `14` rows.
  - `fakeclue-fake-doc`: `3` synthetic false negatives out of `6` rows.
- Compared with the previous LayerNorm winner, the regression is concentrated in receipts/OCR real false positives and FakeClue fake-doc false negatives.

Document decision:

- This is a real warning, but the slice is too small to outweigh the improvements on `val_static`, `val_distorted`, `val_faces`, `val_low_quality`, and GAS-old by itself.
- Before package, either add a small document replay/hard-bucket pass or explicitly accept this as a low-row-count warning and rely on GASBench to decide.

## 32. Document Replay Repair Attempt

Goal:

- Try one small Option B repair for the `val_documents` regression before package work.
- Keep the DCPT setup unchanged.
- Change only the hard-bucket failure replay source toward document/OCR/receipt rows.

Training-side replay file:

```text
sn34_discriminator/artifacts/reports/document_replay_failures_train.parquet
```

Replay rows:

```text
total = 495
false_positive_real = 363
false_negative_synthetic = 132
```

Main datasets included:

- `Aslan-mingye-OCR-Quality`: `169`
- `large-receipt-image-dataset-SRD`: `58`
- `fakeclue-fake-doc`: `20`
- `fakeclue-real-doc`: `25`
- `nano-receipts`: `26`
- `receipts-i2i`: `16`

Run:

```text
sn34_discriminator/runs/experiments/c2_dcpt_l2_docreplay_layernorm_mil_topk_forensic_g20_hardbucket_eval288_squish/train_report.json
```

Locked validation result:

| Candidate | SN34 | Brier | ECE | MCC | Real FPR | Synthetic FNR | Semisynthetic FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| DCPT L2 candidate | 0.887507 | 0.025732 | 0.011378 | 0.929341 | 0.033333 | 0.037333 | 0.046512 |
| DCPT L2 + document replay | 0.873404 | 0.028774 | 0.016269 | 0.917386 | 0.046667 | 0.036000 | 0.139535 |

Targeted slice check:

```text
sn34_discriminator/artifacts/reports/multislice_docreplay_check_layernorm_mil_topk_288_squish.json
```

| Slice | DCPT SN34 | DocReplay SN34 | Delta | DCPT Brier | DocReplay Brier | DCPT real FPR | DocReplay real FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| val_documents | 0.595807 | 0.571090 | -0.024717 | 0.085566 | 0.093834 | 0.097222 | 0.125000 |
| val_distorted | 0.830044 | 0.821830 | -0.008214 | 0.039579 | 0.040911 | 0.042667 | 0.049333 |
| val_static | 0.907072 | 0.885474 | -0.021598 | 0.021287 | 0.026321 | 0.033333 | 0.046667 |

Decision:

- Reject document replay repair.
- It failed its purpose: `val_documents` got worse.
- It also regressed `val_static`, `val_distorted`, Brier, real FPR, and semisynthetic FNR.
- Keep the previous DCPT L2 candidate as the best current model.
- Treat document weakness as a documented low-row-count warning, not a reason to replace the current candidate.

## 33. C.2.11 Calibration Diagnostics

Goal:

- Turn the locked candidate's calibration from an implicit `train_report.json` field into explicit gate artifacts.
- Verify the calibrator is safe to fold into the package head.
- Save a 15-bin reliability table and reliability diagram for the final C.2 candidate.

Command run:

```text
PYTHONPATH=src python3 -m sn34disc.evaluation.calibration_diagnostics \
  --train-report runs/experiments/c2_dcpt_l2_layernorm_mil_topk_forensic_g20_hardbucket_eval288_squish/train_report.json \
  --val-records runs/experiments/c2_dcpt_l2_layernorm_mil_topk_forensic_g20_hardbucket_eval288_squish/best_val_records.parquet \
  --calibration-records runs/experiments/c2_dcpt_l2_layernorm_mil_topk_forensic_g20_hardbucket_eval288_squish/best_calibration_records.parquet \
  --report artifacts/reports/c2_11_calibration_dcpt_l2_layernorm_mil_topk_288_squish.json \
  --reliability-parquet artifacts/reports/c2_11_calibration_dcpt_l2_layernorm_mil_topk_288_squish_reliability.parquet \
  --reliability-png artifacts/reports/c2_11_calibration_dcpt_l2_layernorm_mil_topk_288_squish_reliability.png
```

Artifacts:

- `sn34_discriminator/artifacts/reports/c2_11_calibration_dcpt_l2_layernorm_mil_topk_288_squish.json`
- `sn34_discriminator/artifacts/reports/c2_11_calibration_dcpt_l2_layernorm_mil_topk_288_squish_reliability.parquet`
- `sn34_discriminator/artifacts/reports/c2_11_calibration_dcpt_l2_layernorm_mil_topk_288_squish_reliability.png`

Calibration result:

| Item | Value |
|---|---:|
| Gate status | pass |
| Temperature | 0.726509 |
| Bias class 0 | +0.049239 |
| Bias class 1 | -0.049239 |
| Max abs bias | 0.049239 |
| Temperature bound | pass, inside [0.5, 2.0] |
| Bias bound | pass, <= 1.0 |

Validation before/after calibration:

| Metric | Before | After |
|---|---:|---:|
| SN34 | 0.886587 | 0.887507 |
| Brier | 0.026093 | 0.025732 |
| ECE | 0.028709 | 0.011378 |
| MCC | 0.930670 | 0.929341 |

Calibration split after calibration:

| Metric | Value |
|---|---:|
| SN34 | 0.894542 |
| Brier | 0.024689 |
| ECE | 0.012276 |
| MCC | 0.941333 |

Decision:

- C.2.11 passes.
- Calibration improves Brier and ECE and does not materially regress SN34.
- Use the current project folding convention in Block D:

```text
z_cal = z / T + bias_calib
W_new = W / T
b_new = b / T + bias_calib
```

- The diagnostics script notes that saved records are already calibrated. Temperature-only versus temperature+bias comparison would require a raw-logit rerun that stores raw logits. Do not block Block D on that because the active temperature+bias calibrator is in bounds and passed the SN34/Brier/ECE gate.

## 34. Block F Plan Update From `docs/importan_2.md` And Leaderboard Pressure

Context:

- The visible BitMind competition board shows top recent models around `90%+` aggregate score with Brier around `0.021`.
- This is not directly comparable to local SN34 because validator data is private and evolving, but it means Block F should not be weak or overly conservative once Blocks D/E pass.
- Rented H100/A6000/A100 changes training feasibility, not the submitted package contract. A big model still has to fit package/runtime/parity/calibration gates.

Docs updated:

- `docs/plan_remaining.md`
- `docs/architecture_final.md`
- `docs/how_todos.md`

Block F changes added:

- Keep DINOv3-L as first rental backbone because it is already validated locally.
- Add DINOv3-L LoRA `r=32, alpha=64` as the main high-capacity rental LoRA branch.
- Keep LoRA ranks `{8,16,32}` with alpha `2r`; merge adapters before export and never import PEFT in submitted `model.py`.
- Add high-resolution rental verification at `384/448/512` with per-resolution calibration and GASBench timing.
- Add DINOv3-H/large before any 7B-class route.
- Treat 7B-class DINOv3 as a ceiling experiment only because package size, validator VRAM, and batch runtime can erase training gains.
- Add multiview/TTA as a Block F/F+ branch that fuses raw logits before softmax and recalibrates fused logits.
- Add PE/MetaCLIP2 heterogeneous branch only after the single DINOv3 package clears gates.
- Add patch-level MIL supervision, SimLBR/LBR-style real-boundary regularization, and DOCL-style multi-layer feature consistency as failure-directed Block F/F+ experiments.

Current next step:

- Block D export, preflight, parity, and ZIP are now complete first-pass.
- Next step is Block E GASBench debug using the zipped package.

## 35. Block D Package Export

Goal:

- Export the current best candidate into the BitMind/Safetensors package format.
- Preserve the locked C.2 path: `DINOv3-L + 288/squish + mil_topk + layernorm + DCPT L2`.
- Embed the C.2.11 calibrator in package forward inference.

Why embedded calibrator, not folded Linear:

- The current head is `mil_topk`, not a single final Linear layer.
- It fuses global logits and top-k patch logits.
- Folding `z / T + bias` into one Linear layer would be wrong unless every fused classifier path is adjusted consistently.
- Embedding the calibrator as package buffers is safer and exactly matches the C.2.11 calibrated logits.

New code:

- `sn34_discriminator/src/sn34disc/packaging/export_dinov3_candidate_package.py`
- `sn34_discriminator/src/sn34disc/packaging/validate_train_package_parity.py` updated to support `head_mode=mil_topk`, `tuning_mode=layernorm`, `trainable_params.safetensors`, disabled processor resize for locked `288+squish`, and calibrated training logits.

Package:

```text
sn34_discriminator/packages/image_detector_dinov3_l_mil_topk_ln_dcpt_288/
```

ZIP:

```text
sn34_discriminator/artifacts/packages/image_detector_dinov3_l_mil_topk_ln_dcpt_288.zip
```

ZIP result:

| Item | Value |
|---|---:|
| Status | pass |
| Zip size | 1,126,658,176 bytes |
| 5GB gate | pass |

Export report:

```text
sn34_discriminator/artifacts/reports/image_detector_dinov3_l_mil_topk_ln_dcpt_288_export.json
```

Static import validation:

```text
sn34_discriminator/artifacts/reports/image_detector_dinov3_l_mil_topk_ln_dcpt_288_imports.json
```

Result:

- Static import validation passed.
- Package `model.py` does not import PEFT, MLflow, network libraries, pickle, subprocess, or other blocked runtime tools.

Offline preflight:

```text
sn34_discriminator/artifacts/reports/image_detector_dinov3_l_mil_topk_ln_dcpt_288_offline_b1_b8_fp32_bf16.json
sn34_discriminator/artifacts/reports/image_detector_dinov3_l_mil_topk_ln_dcpt_288_offline_b32_fp32.json
```

Preflight results:

| Batch | Dtype | Status | CPU elapsed |
|---:|---|---|---:|
| 1 | fp32 | pass | 1.75s |
| 8 | fp32 | pass | 14.70s |
| 1 | bf16 | pass | 7.26s |
| 8 | bf16 | pass | 60.89s |
| 32 | fp32 | pass | 58.05s |

Notes:

- This machine reported `gpu_available=False` during offline package tests, so those are CPU timings.
- Batch-32 bf16 was not run locally because CPU bf16 is slow and not representative of validator GPU behavior.
- Batch-32 fp32 passed shape, determinism, finite-logit, and no-regression checks.

Train-package parity:

```text
sn34_discriminator/artifacts/reports/image_detector_dinov3_l_mil_topk_ln_dcpt_288_parity_fp32_bf16_8.json
```

Parity results:

| Dtype | Max abs diff | Mean abs diff | Prediction agreement | Gate |
|---|---:|---:|---:|---|
| fp32 | 0.0000016689 | 0.0000005662 | 1.0 | pass |
| bf16 | 0.0 | 0.0 | 1.0 | pass |

Decision:

- Block D first pass is complete.
- The package is safe enough to move to Block E debug.
- Do not rent GPU yet. Run GASBench debug/small/GAS-Station first.

## 36. Block E.1/E.2 GASBench First Pass

Date: 2026-04-30

Package tested:

```text
sn34_discriminator/packages/image_detector_dinov3_l_mil_topk_ln_dcpt_288/
```

ZIP artifact:

```text
sn34_discriminator/artifacts/packages/image_detector_dinov3_l_mil_topk_ln_dcpt_288.zip
```

### E.1 Debug

Command:

```bash
sn34_discriminator/scripts/run_gasbench_image.sh \
  sn34_discriminator/packages/image_detector_dinov3_l_mil_topk_ln_dcpt_288 \
  --debug
```

Report:

```text
sn34_discriminator/artifacts/benchmarks/image_20260430_211533/results.json
sn34_discriminator/artifacts/benchmarks/image_20260430_211533/records.parquet
```

Result:

| Metric | Value |
|---|---:|
| Completed | true |
| Duration | 22.08s |
| Samples | 500 |
| Dataset | gasstation-generated-images |
| Accuracy | 68.80% |
| Brier | 0.2513 |
| SN34 | 0.0000 |
| Avg inference | 16.3ms |
| P95 inference | 37.7ms |

Interpretation:

- Package loading, bf16 GPU inference, raw logits, uint8 input path, and runtime all passed.
- Debug mode sampled only synthetic GAS-Station images, so the `SN34=0` value is not a balanced benchmark score.
- The `68.8%` synthetic recall and Brier worse than random are a real warning for fresh GAS W18.

### E.2 Small

Initial `--small` without `--skip-missing` stalled on missing/cache-heavy OpenFake download and produced no completed `results.json`.

Completed command:

```bash
sn34_discriminator/scripts/run_gasbench_image.sh \
  sn34_discriminator/packages/image_detector_dinov3_l_mil_topk_ln_dcpt_288 \
  --small \
  --skip-missing
```

Report:

```text
sn34_discriminator/artifacts/benchmarks/image_20260430_213008/results.json
sn34_discriminator/artifacts/benchmarks/image_20260430_213008/records.parquet
```

Result:

| Metric | Value |
|---|---:|
| Completed | true |
| Duration | 167.76s |
| Samples | 7,703 |
| Accuracy | 91.04% |
| MCC | 0.8209 |
| Brier | 0.0691 |
| SN34 | 0.7064 |
| Avg inference | 17.4ms |
| P95 inference | 20.5ms |

Media results:

| Media type | Accuracy |
|---|---:|
| real | 96.72% |
| synthetic | 83.59% |
| semisynthetic | 88.00% |

Worst domains by accuracy/Brier:

| Dataset | Accuracy | Main error |
|---|---:|---|
| fakeclue-fake-ffpp | 35% | fake as real |
| fakeclue-fake-doc | 36% | fake as real |
| genimage-midjourney | 64% | fake as real |
| nano-banana-150k | 64% | fake as real |
| gasstation-generated-images | 68.8% | fake as real |
| celeb-a-hq | 69% | real as fake |
| pica-100k | 78% | fake as real |
| bananamark-dataset | 76% | fake as real |

Diagnostic calibration on the E.2 records only:

| Diagnostic | SN34 | Brier | Accuracy |
|---|---:|---:|---:|
| current package | 0.7064 | 0.0691 | 91.04% |
| refit T+bias on same records | 0.7287 | 0.0633 | 91.56% |
| scalar synthetic-up shift | 0.7272 | 0.0639 | 91.67% |

This diagnostic proves the E.2 weakness is not just the embedded calibrator. Calibration helps slightly, but the dominant issue is missing/fresh-domain coverage: FakeClue fake-doc/FFPP, GenImage-Midjourney, Nano-Banana, and GAS W18.

Decision:

- E.1 debug package gate passed.
- E.2 small runtime/package gate passed.
- E.2 SN34 threshold `>=0.55` passed.
- E.2 Brier gate failed: `0.0691` is far above local Brier `0.0257` and above the local+0.02 guardrail.
- Do not run GASBench full on this package as a push candidate.
- Next best work is B.2.9 rental-grade data widening and then F.1 logit-shift calibration/recalibration, with special focus on fresh GAS, FakeClue fake-doc, FakeClue fake-FFPP, GenImage-Midjourney, Nano-Banana, Pica, and document/receipt domains.

## 37. B.2.9 + Balanced Repair Training — GASBench Small

Date: 2026-05-01

### B.2.9 Data Widening

- Rebuilt manifest from full gasbench cache: GAS W15+W16+W17+W18 (95k GAS images on disk).
- Added taxonomy columns: `domain`, `generator_family_type`, `deepfake_type`.
- Pulled P0 datasets to 200 each: FakeClue fake-doc/ffpp/real variants, Nano-banana, GenImage-MJ, celeb-a-hq, ffhq-256, idnet-2025, ms-coco-unique, open-image-v7, pica-100k, journeydb, klingai-images, ideogram-27k, bananamark-dataset.
- Built GAS-capped balanced splits: GAS capped at 750 per week (3k total GAS = 26% of fake). Total: 16k train (8k real, 8k fake), 2k val, 2k cal.
- New packages: `image_detector_dinov3_l_mil_topk_ln_b29_balanced`.

### F.1 Logit-Shift Alpha Infrastructure

- Added `calibrator_alpha` parameter to `model.py` (default `0.0`, backward compatible).
- Wrote `sn34disc/calibration/logit_shift_alpha.py`: grid-search + refinement fitter, `--records` + `--config` CLI.

### Training

- Architecture: DINOv3-L + LayerNorm-only + mil_topk + 288/squish + forensic γ=2.0 + hard-bucket (family=0.20, dataset=0.15) + DCPT L2 (kl=0.25).
- Run: `b29_repair_balanced_layernorm_l_288`; 3 epochs completed.
- Local val progression:
  - Epoch 1: SN34 `0.9306`, Brier `0.0163`
  - Epoch 2: SN34 `0.9384`, Brier `0.0142`
  - Epoch 3: SN34 `0.9517`, Brier `0.0113`
- Calibrator: T=1.0, bias=[0,0] — model is self-calibrated from Brier-weighted forensic loss.

### E.2 GASBench Small (Balanced B.2.9)

Package:

```text
sn34_discriminator/packages/image_detector_dinov3_l_mil_topk_ln_b29_balanced/
```

Report:

```text
sn34_discriminator/artifacts/benchmarks/image_20260501_152418/results.json
```

Result:

| Metric | Original E.2 | **Balanced B.2.9** | Change |
|---|---:|---:|---|
| SN34 | 0.7064 | **0.8450** | +0.139 |
| Brier | 0.0691 | **0.0360** | −0.033 |
| Accuracy | 91.0% | **95.3%** | +4.3pp |
| MCC | 0.8209 | **0.9070** | +0.086 |
| Avg inference | 17.4ms | 16.9ms | — |

Media type breakdown:

| Type | Accuracy |
|---|---:|
| real | 98.95% |
| synthetic | 91.16% |
| semisynthetic | 84.50% |

Key domain improvements:

| Dataset | Original | Balanced B.2.9 |
|---|---:|---:|
| fakeclue-fake-ffpp | 35% | **69%** |
| fakeclue-fake-doc | 36% | **58%** |
| genimage-midjourney | 64% | **94%** |
| nano-banana-150k | 64% | **70%** |
| gasstation-generated-images | 68.8% | **82%** |
| celeb-a-hq (real FP) | 69% | **100%** |
| face-swap (semisynthetic) | 88% | **94%** |
| SFHQ-part3 | ~60% | **98%** |

Remaining weak domains:

| Dataset | Accuracy | Note |
|---|---:|---|
| fakeclue-fake-doc | 58% | Still weakest fake |
| fakeclue-fake-ffpp | 69% | Face-swap FFPP still hard |
| receipts-i2i | 75% | Semisynthetic receipts |
| gasstation | 82% | Still room for improvement |

Decision:

- E.2 SN34 `0.8450` passes threshold `>=0.55` and exceeds previous best `0.7064` by `+0.139`.
- E.2 Brier `0.0360` improved significantly (was `0.0691`). Still above top-miner level `~0.021` but not failing gate.
- Balanced B.2.9 package is now the new champion candidate.
- Next: run GASBench GAS-Station-only diagnostic, then decide on Block F rental or continue local tuning.
- F.1 logit-shift alpha can be applied to push Brier toward `0.025–0.030` before rental.

## 38. F.1 Logit-Shift Alpha Calibration — GASBench Small

Date: 2026-05-01

Package: `sn34_discriminator/packages/image_detector_dinov3_l_mil_topk_ln_b29_balanced`
Alpha applied: `calibrator_alpha = 0.4462` (fitted on 2,000-row B.2.9 calibration split)
Report: `sn34_discriminator/artifacts/benchmarks/image_20260501_163839/results.json`

### Progress table

| Metric | Orig C.2 | B.2.9 balanced | B.2.9 + α |
|---|---:|---:|---:|
| SN34 | 0.7064 | 0.8450 | **0.8723** |
| Brier | 0.0691 | 0.0360 | **0.0296** |
| Accuracy | 91.0% | 95.3% | **96.2%** |
| MCC | 0.821 | 0.907 | **0.924** |

### Domain improvements with alpha

| Dataset | Orig | B.2.9 | +alpha | Δ |
|---|---:|---:|---:|---|
| fakeclue-fake-doc | 36% | 58% | **82%** | +24pp |
| fakeclue-fake-ffpp | 35% | 69% | **81%** | +12pp |
| nano-banana-150k | 64% | 70% | **80%** | +10pp |
| genimage-midjourney | 64% | 94% | **96%** | +2pp |
| gasstation | 68.8% | 82% | **86%** | +4pp |
| receipts-i2i | 88% | 75% | **83%** | +8pp |
| celeb-a-hq real | 69% | 100% | **100%** | = |

### Media type

| Type | Accuracy |
|---|---:|
| real | 97.98% |
| synthetic | 94.28% |
| semisynthetic | 89.50% |

Real accuracy dropped slightly (99%→98%) — expected trade-off for catching more fakes. Synthetic +3pp, semisynthetic +5pp.

### Decision

- Current champion: `image_detector_dinov3_l_mil_topk_ln_b29_balanced` with `calibrator_alpha=0.4462`.
- Brier `0.0296` is a substantial improvement. Top miner gap is ~0.008 Brier.
- No catastrophic domain failure remaining. Worst domains: fakeclue-fake-doc 82%, fakeclue-fake-ffpp 81%, nano-banana 80%.
- Next decision: B.2.9.1 targeted data repair OR Block F rental OR testnet with current champion.
