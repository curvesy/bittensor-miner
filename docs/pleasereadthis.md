# Current Execution Resume And No-Rush Plan

Date: 2026-04-27

This document is the active resume after reading:

- `docs/plan_final.md`
- `docs/architecture_final.md`
- `docs/how_todos.md`
- `docs/todos_final.md`
- `docs/what_till_now.md`
- the previous audit notes in this file
- the local `bitmind-subnet` and `gasbench` repos
- the real artifacts created under `sn34_discriminator/`

This document replaces the older pasted audit text that said DINOv3 was not started. That was true before the latest work, but it is no longer true.

## 1. Current Truth

Do not push mainnet now.

Do not treat the proof DINO run as mainnet evidence.

Do not rent serious A100/H100 GPU time yet.

Do not start full DINOv3-L fine-tuning yet.

Do not build ONNX paths.

Do not add `peft` to submitted package code.

Do not calibrate on one-class data.

Do not trust smoke or proof scores as final model quality.

The current goal is to finish the full local research/training pipeline, test it hard, run testnet/production-style operation for about one week, and only then decide on mainnet.

## 2. What We Built

Working project:

- `sn34_discriminator/`

Main source tree:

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

## 3. Ground Truth Contract Verified

The local repos define the current contract:

- Submission package uses Safetensors.
- Package contains `model_config.yaml`, `model.py`, and one or more `*.safetensors`.
- `model.py` defines `load_model(weights_path, num_classes=2, **kwargs)`.
- Image input is uint8 `[B, 3, H, W]`.
- Image output is raw logits `[B, 2]`.
- Class `0` means real.
- Class `1` means synthetic.
- Semisynthetic maps to binary synthetic label `1`.
- ONNX notes are stale for current submission work.
- Submitted package must not import `peft`.
- Submitted package must avoid blocked imports such as `os`, `sys`, `subprocess`, `requests`, `pickle`, `multiprocessing`, `eval`, and `exec`.
- SN34 scoring uses MCC and Brier.
- Brier has high importance, so calibration is mandatory.

Important score rule:

```text
MCC_norm   = max(0, min(1, (MCC + 1) / 2)) ** 1.2
Brier_norm = max(0, (0.25 - Brier) / 0.25) ** 1.8
sn34_score = sqrt(MCC_norm * Brier_norm)
```

## 4. Day-0 Verification Done

Created reports:

- `sn34_discriminator/artifacts/reports/day0_environment.md`
- `sn34_discriminator/artifacts/reports/day0_versions.json`
- `sn34_discriminator/artifacts/reports/day0_allowed_imports.json`
- `sn34_discriminator/artifacts/reports/day0_dataset_counts.json`
- `sn34_discriminator/artifacts/reports/day0_safetensors_spec.md`
- `sn34_discriminator/artifacts/reports/current_contract.json`
- `sn34_discriminator/artifacts/reports/day0_gascli_push_help.txt`
- `sn34_discriminator/artifacts/reports/day0_gascli_perf_help.txt`
- `sn34_discriminator/artifacts/reports/day0_gasbench_run_help.txt`
- `sn34_discriminator/artifacts/reports/day0_gasbench_download_help.txt`

Open Day-0 items:

- Re-run contract verification weekly.
- Record DINOv3 license acceptance per checkpoint.
- Verify `submissions_max` from a live upload response later.
- Verify reward pool and vertical pool behavior from current validator code before economics decisions.

## 5. Smoke Package Done

Smoke package:

- `sn34_discriminator/packages/image_detector_dino_smoke/`

Artifacts:

- `sn34_discriminator/artifacts/packages/image_detector_dino_smoke.zip`
- `sn34_discriminator/artifacts/packages/image_detector_dino_smoke_manifest.json`

Purpose:

- Prove Safetensors loading.
- Prove BitMind package shape.
- Prove import validation.
- Prove uint8 image input.
- Prove `[B, 2]` logits.
- Prove GASBench can load our model.

This is not a real DINO model and must not be pushed.

## 6. Package Tooling Hardened

Implemented:

- `sn34_discriminator/src/sn34disc/packaging/common.py`
- `sn34_discriminator/src/sn34disc/packaging/validate_imports.py`
- `sn34_discriminator/src/sn34disc/packaging/test_offline_package.py`
- `sn34_discriminator/src/sn34disc/packaging/check_logit_parity.py`
- `sn34_discriminator/src/sn34disc/packaging/export_safetensors.py`
- `sn34_discriminator/src/sn34disc/packaging/render_model_config.py`
- `sn34_discriminator/src/sn34disc/packaging/render_model_py.py`
- `sn34_discriminator/src/sn34disc/packaging/zip_package.py`
- `sn34_discriminator/src/sn34disc/packaging/package_manifest.py`

Implemented scripts:

- `sn34_discriminator/scripts/preflight_image.sh`
- `sn34_discriminator/scripts/run_gasbench_image.sh`

Hardened and verified:

- Fresh import per offline test.
- Socket/network blocking during offline package test.
- bf16 and fp32 no-NaN/no-Inf paths.
- Golden-logits regression support.
- Logit parity fields: max_abs_diff, mean_abs_diff, prediction_agreement, dtype, tolerance, status.
- DINO package offline-weight path.
- Strict import validation before zip.

Still pending:

- LoRA-merge parity waits until there is a real LoRA candidate.

## 7. GASBench Debug Proved

Successful debug benchmark:

- `sn34_discriminator/artifacts/benchmarks/image_20260427_015004/results.json`
- `sn34_discriminator/artifacts/benchmarks/image_20260427_015004/records.parquet`

Result:

- samples: `58`
- all synthetic
- accuracy: `100%`
- Brier: `0.1366`
- SN34: `0.3238`

Meaning:

- Package loading works.
- GASBench execution works.
- Cache/download path works when network is allowed.
- The score is not meaningful model quality.

## 8. Data Pipeline Base Done

Implemented:

- `sn34_discriminator/src/sn34disc/data/common.py`
- `sn34_discriminator/src/sn34disc/data/read_gasbench_configs.py`
- `sn34_discriminator/src/sn34disc/data/build_manifest.py`
- `sn34_discriminator/src/sn34disc/data/dedupe_images.py`
- `sn34_discriminator/src/sn34disc/data/sample_balanced.py`
- `sn34_discriminator/src/sn34disc/data/provenance_extractor.py`
- `sn34_discriminator/src/sn34disc/data/download_hf.py`
- `sn34_discriminator/src/sn34disc/data/audit_priority_sources.py`
- `sn34_discriminator/src/sn34disc/data/split_manifest.py`

Built:

- GASBench dataset audit: `397` config rows.
- Tier-0 GAS-Station image manifest: `58` rows.
- Priority Hugging Face source audit: `13/13` sources responded.
- Proof cached image manifest: `2057` rows.
- Proof balanced image split: `2000` rows.

Proof split:

- train: `700` real, `700` synthetic/semisynthetic
- validation: `150` real, `150` synthetic/semisynthetic
- calibration: `150` real, `150` synthetic/semisynthetic

Important limitation:

- The positive class is mostly `face-swap` semisynthetic.
- Pure synthetic coverage is only a tiny GAS-Station slice.
- This is proof data, not serious candidate data.

## 9. Metrics And Calibration Done

Implemented:

- `sn34_discriminator/src/sn34disc/evaluation/metrics.py`
- `sn34_discriminator/src/sn34disc/evaluation/reports.py`
- `sn34_discriminator/src/sn34disc/training/losses.py`
- `sn34_discriminator/src/sn34disc/calibration/logit_calibrator.py`

Validated:

- Local MCC matches GASBench.
- Local Brier matches GASBench.
- Local SN34 matches GASBench.
- Local BCE matches GASBench.
- Calibration refuses one-class data.

Calibration is mandatory because Brier has exponent `1.8`.

## 10. Real DINOv3-B Proof Run Done

This is the main update that makes old audit text stale.

Implemented:

- `sn34_discriminator/src/sn34disc/models/dinov3_binary.py`
- `sn34_discriminator/src/sn34disc/models/inspect_backbone_config.py`
- `sn34_discriminator/src/sn34disc/training/train_frozen_probe.py`
- `sn34_discriminator/scripts/train_frozen_probe.sh`

Clean run:

- `sn34_discriminator/runs/experiments/frozen_probe_dinov3_b_clean/`

Artifacts:

- `frozen_probe_head.safetensors`
- `train_report.json`
- `best_val_records.parquet`
- `best_calibration_records.parquet`
- `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_b_clean_eval_report.json`
- `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_b_clean_calibration.json`
- `sn34_discriminator/artifacts/calibration/frozen_probe_dinov3_b_clean_calibrator.safetensors`

Validation before calibration:

- accuracy: `0.9900`
- MCC: `0.9802`
- Brier: `0.00879`
- SN34: `0.96253`
- ECE: `0.03194`

Calibration split before calibration:

- accuracy: `0.9933`
- MCC: `0.9867`
- Brier: `0.00755`
- SN34: `0.96887`
- ECE: `0.02952`

Calibration split after calibration:

- accuracy: `0.9933`
- MCC: `0.9867`
- Brier: `0.00499`
- SN34: `0.97810`
- ECE: `0.00963`

Meaning:

- DINOv3-B loading works.
- Frozen-probe training works.
- Evaluation works.
- Calibration works.
- The path is real, not mock.

Limitation:

- This run is proof-only because data coverage is too narrow.
- It must not be used as mainnet push evidence.

## 11. Block B Candidate Data Gate

This gate used to block serious training. It now passes for candidate training.

Strict candidate cache report:

- `sn34_discriminator/artifacts/reports/block_b_strict_coverage_gate.json`

Current status:

- `pass`
- allowed use: `candidate_training`
- block serious training: `false`
- block push: `false` by data coverage only

Strict deduped cache:

- rows: `28883`
- real: `14504`
- pure synthetic: `13281`
- semisynthetic/hard: `1098`
- synthetic generator families: `43`
- GAS-Station weeks: `2`
- manifest: `sn34_discriminator/artifacts/manifests/block_b_cached_images_manifest_strict_deduped.parquet`
- manifest sha256: `492b3941c4142173d1dd33380d627d76301cf0264dd96a070df866cb5fe9a72c`

Candidate split:

- rows: `10000`
- train: `3500` real and `3500` positive
- validation: `750` real and `750` positive
- calibration: `750` real and `750` positive
- real total: `5000`
- synthetic total: `4638`
- semisynthetic total: `362`
- split leakage: `0` SHA256 overlap and `0` pHash overlap across train, validation, and calibration
- manifest: `sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits.parquet`
- manifest sha256: `11e1648b69b5732f31e330fa00a7a02359141e07d8610a6b24c5b6b0fc470b0e`

Pure synthetic means fully AI-generated images, not edited real images.

Examples of useful pure synthetic families:

- GAS-Station images
- Flux family
- Stable Diffusion / SDXL / SD3 family
- DALL-E / Dalle-3 style family
- Midjourney / JourneyDB family
- Ideogram family
- Kling image family
- Janus / Seedream / Nano-Banana style families if accessible

Semisynthetic/hard-case sources are still useful but should not dominate:

- `bitmind/face-swap`
- `bitmind/FakeClue`
- `Rapidata/bananamark-dataset`

Remaining data improvement before expensive final GPU runs:

- Increase GAS-Station weeks beyond `2` if new weeks become available.
- Build larger optional full-data candidate splits after the model code path is stable.
- Keep the current 10k split as the reproducible Block B baseline.

## 11A. First Block B DINOv3-B Candidate Baseline

Run:

- `sn34_discriminator/runs/experiments/frozen_probe_dinov3_b_block_b_candidate/`

Backbone:

- `facebook/dinov3-vitb16-pretrain-lvd1689m`

Training:

- frozen DINOv3-B probe
- one epoch
- batch size `16`
- LR `1e-3`
- weight decay `1e-4`
- device: CUDA

Validation metrics:

- accuracy: `0.931333`
- MCC: `0.862674`
- Brier: `0.052061`
- ECE: `0.036337`
- SN34: `0.776598`
- real FPR: `0.066667`
- synthetic FNR: `0.070667`
- semisynthetic FNR: `0.272727`

Calibration split before calibration:

- accuracy: `0.928000`
- MCC: `0.856012`
- Brier: `0.052331`
- ECE: `0.027109`
- SN34: `0.773981`

Calibration split after calibration:

- accuracy: `0.928000`
- MCC: `0.856027`
- Brier: `0.051262`
- ECE: `0.012908`
- SN34: `0.777748`
- temperature: `0.753645`
- bias: `[0.0448675, -0.0448675]`

Artifacts:

- head: `sn34_discriminator/runs/experiments/frozen_probe_dinov3_b_block_b_candidate/frozen_probe_head.safetensors`
- head sha256: `f2e157d7b669766bb76061fda061583c68e5c9ebb13910637d377f348c3397d5`
- calibrator: `sn34_discriminator/artifacts/calibration/frozen_probe_dinov3_b_block_b_candidate_calibrator.safetensors`
- calibrator sha256: `735b58940d0fc5b3619301b7937b3eb12d0e53f3fa824f27c859902b0a9f07b0`
- eval report: `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_b_block_b_candidate_eval_report.json`
- calibration report: `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_b_block_b_candidate_calibration.json`
- failures: `sn34_discriminator/artifacts/benchmarks/frozen_probe_dinov3_b_block_b_candidate_failures.parquet`
- failure buckets: `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_b_block_b_candidate_failure_buckets.json`

Interpretation:

- This is the first real candidate-data baseline.
- The earlier proof DINO score was inflated by narrow data; this score is more believable.
- Calibration is working because Brier and ECE improved without sacrificing accuracy.
- Semisynthetic/hard cases are the main weakness.
- This model is still not push-ready.

Failure-bucket priorities:

- GAS-Station false negatives: `18` misses, all synthetic, mostly week `2026W15`.
- Face-swap semisynthetic false negatives: `12` misses.
- FaceDisguiseDatabase false-positive real images: `11` misses.
- Global false negatives: `53`.
- Global false positives: `50`.

Next training should target these buckets before adding exotic architecture.

## 11B. First Block B DINOv3-L Candidate Baseline

Run:

- `sn34_discriminator/runs/experiments/frozen_probe_dinov3_l_block_b_candidate/`

Backbone:

- `facebook/dinov3-vitl16-pretrain-lvd1689m`

Training:

- frozen DINOv3-L probe
- one epoch
- batch size `4`
- LR `1e-3`
- weight decay `1e-4`
- device: CUDA

Validation metrics:

- accuracy: `0.941333`
- MCC: `0.883374`
- Brier: `0.042028`
- ECE: `0.017140`
- SN34: `0.817339`
- real FPR: `0.038667`
- synthetic FNR: `0.078667`
- semisynthetic FNR: `0.250000`

Calibration split before calibration:

- accuracy: `0.942667`
- MCC: `0.886595`
- Brier: `0.044282`
- ECE: `0.020335`
- SN34: `0.810191`

Calibration split after calibration:

- accuracy: `0.938667`
- MCC: `0.877533`
- Brier: `0.043274`
- ECE: `0.017111`
- SN34: `0.811417`
- temperature: `0.965020`
- bias: `[-0.2295103, 0.2295104]`

Artifacts:

- head: `sn34_discriminator/runs/experiments/frozen_probe_dinov3_l_block_b_candidate/frozen_probe_head.safetensors`
- head sha256: `83d3a5b5d0874931442c303513ae77363c9fbebded789a677e072f62169e0ce4`
- calibrator: `sn34_discriminator/artifacts/calibration/frozen_probe_dinov3_l_block_b_candidate_calibrator.safetensors`
- calibrator sha256: `f5d8c00352bba59e6c6d9ff7a1cb637ec7293f40ec440c5d544c8fdce2f247c4`
- eval report: `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_l_block_b_candidate_eval_report.json`
- calibration report: `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_l_block_b_candidate_calibration.json`
- failures: `sn34_discriminator/artifacts/benchmarks/frozen_probe_dinov3_l_block_b_candidate_failures.parquet`
- failure buckets: `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_l_block_b_candidate_failure_buckets.json`

Comparison against DINOv3-B:

- DINOv3-B validation SN34: `0.776598`
- DINOv3-L validation SN34: `0.817339`
- DINOv3-L is the current best Block B frozen-probe baseline.
- DINOv3-L reduced false positives from `50` to `29`.
- DINOv3-L still has synthetic/GAS-Station and face-swap misses.
- This is still not push-ready because it has not passed package preflight, GASBench small, GAS-Station-only, rollback policy, or testnet week.

## 12. What The Other Agent Said That Is Good

Keep these ideas:

- Block A plumbing before scaling is correct.
- Block B data completion before GPU rental is correct.
- Block C should be a long research/training phase, not a rush-to-push phase.
- Use MLflow or W&B before serious experiments.
- Test DINO package offline before relying on it.
- Add stronger bf16 and NaN/Inf checks.
- Add socket/network block in offline package tests.
- Strengthen balanced sampler by class, generator family, dataset cap, and GAS week.
- Strengthen cross-split leakage detection by SHA256 and pHash.
- Add focal loss and label smoothing experiments.
- Add current contract verification as a reusable script.
- Add testnet/prod-style operation for one week before mainnet.

Corrected stale parts:

- DINOv3 baseline is no longer `NOT STARTED`.
- `dinov3_binary.py` now exists.
- `inspect_backbone_config.py` now exists.
- DINOv3-B frozen probe has been trained once.
- Calibration has been run on balanced proof data.

Still true:

- LoRA/full fine-tune has not started.
- MetaCLIP2 has not started.
- Two-expert ensemble has not started.
- Token-ranked/MAC head is not fully tested.
- TTA is not tested.
- Full GASBench is not done.
- Testnet week is not done.
- Mainnet is not ready.

## 13. Experiment Tracking Decision

Current project has JSONL registries but no real experiment tracker.

This is acceptable for proof.

It is not enough for a week of serious training.

Recommended choice:

- Use W&B if speed and UI matter most.
- Use MLflow if local ownership and offline operation matter most.

For this project, prefer MLflow first because:

- runs stay local
- rented GPU machines can log to local filesystem
- no dependency on cloud UI
- registries already live in the repo structure
- it fits weekly operation and replay/debug artifacts

W&B can still be added later for nicer visual comparison.

Minimum tracker requirements:

- run id
- git commit
- data manifest hash
- model config
- training config
- checkpoint path
- calibration path
- validation metrics
- calibration metrics
- per-slice metrics
- failure parquet path
- package path if packaged
- benchmark path if benchmarked

## 14. No-Rush Execution Order

This replaces any push-first thinking.

### Block A: Plumbing Hardening

Do this before serious data scale or GPU rental.

A1. Implement `verification/current_contract.py`.

A2. Re-run current contract against local repos and write a dated report.

A3. Harden `packaging/common.py` so package import is fresh per test.

A4. Add socket/network blocking to offline package test.

A5. Add bf16 and fp32 offline package paths.

A6. Add no-NaN/no-Inf assertions for both dtype paths.

A7. Add golden-logits regression to offline package test.

A8. Expand logit parity to report max_abs_diff, mean_abs_diff, prediction_agreement, dtype, tolerance, and status.

A9. Add LoRA-merge parity test using a small toy model or later LoRA candidate.

A10. Strengthen `sample_balanced.py` for class balance, generator-family balance, dataset cap, and GAS-week target.

A11. Strengthen `dedupe_images.py` for cross-split leakage by SHA256 and pHash.

A12. Add focal loss and label smoothing options in `training/losses.py`.

A13. Add MLflow logging hooks to training code.

A14. Build or design a real DINO offline package path.

A15. Gate A passes only when package tests are fail-closed and sampler/leakage tests pass.

### Block B: Candidate Data Build

Status: completed for the first real candidate baseline.

B1. Download and index more pure synthetic sources.

B2. Download and index more real sources.

B3. Download and index semisynthetic/hard-case sources.

B4. Pull more GAS-Station weeks when available.

B5. Record license, gated status, revision, sample count, and risk notes per dataset.

B6. Build Tier-1 real manifest.

B7. Build Tier-1 pure synthetic manifest.

B8. Build Tier-1 semisynthetic/hard manifest.

B9. Run within-manifest dedupe.

B10. Build train, validation, calibration, gas_recent, gas_old, semisynthetic, distorted, face/document/human slices where possible.

B11. Run cross-split leakage checks.

B12. Run synthetic coverage gate.

B13. Gate B passes only when coverage, leakage, and calibration split requirements pass.

Current Block B status:

- passed strict coverage gate
- passed split leakage gate
- passed balanced calibration split gate
- produced first DINOv3-B candidate baseline

### Block C: Research And Training Phase

This is where we spend time with the model.

No mainnet during Block C.

C1. Train DINOv3-B frozen CLS-only baseline on candidate data.

C2. Train DINOv3-B frozen CLS plus mean-patch baseline.

C3. Train DINOv3-B frozen MAC/token-ranked head.

C4. Train DINOv3-L frozen baseline if memory/runtime is acceptable.

C5. Compare all models by SN34, Brier, MCC, ECE, and per-slice metrics.

C6. Fit temperature-only calibrator.

C7. Fit temperature plus bias calibrator.

C8. Reject calibration if SN34 worsens.

C9. Test distortion curriculum.

C10. Test TTA only if no-TTA runtime has at least 25 percent margin on `gasbench --small`.

Current Block C status:

- C1 is done for one epoch.
- DINOv3-L frozen baseline is done for one epoch and is currently stronger than DINOv3-B.
- Next: hard-bucket training, token-ranked/MAC pooling, then package/GASBench preflight for only the best candidate.

C11. Run hard-negative mining from failure parquet.

C12. Train a second pass using targeted hard negatives.

C13. Test DINOv3-L LoRA after frozen baselines are stable.

C14. Test DINOv3-L full fine-tune only after data and package path are stable.

C15. Compare against proof DINO only as sanity, not as deployment evidence.

C16. Gate C passes only when candidate data scores are stable across validation slices and calibration improves or preserves SN34.

### Block D: Full Local Pipeline Test

Still no mainnet.

D1. Render package candidate.

D2. Validate imports.

D3. Run offline package test.

D4. Run logit parity.

D5. Create package manifest.

D6. Run GASBench debug.

D7. Run GASBench small.

D8. Run GASBench GAS-Station-only.

D9. Run GASBench full only when small and GAS-Station-only are clean.

D10. Parse benchmark records and create failure reports.

D11. Verify package runtime and memory.

D12. Verify rollback package exists.

D13. Gate D passes only when full local pipeline is reproducible and no package rule is violated.

### Block E: One-Week Testnet Or Production-Style Rehearsal

Run this for about one week before mainnet.

E1. Refresh GAS-Station data.

E2. Rebuild manifests.

E3. Run drift monitor.

E4. Train small candidate updates with replay.

E5. Recalibrate on held-out calibration data.

E6. Run debug/small/GAS-Station-only.

E7. Track score deltas by generator family and GAS week.

E8. Track cost per run.

E9. Track GPU health.

E10. Track package stability.

E11. Practice rollback.

E12. Confirm slot behavior and `submissions_max` only when appropriate.

E13. Gate E passes only after one week of stable operation.

### Block F: Mainnet Decision Later

Only after Blocks A to E pass.

F1. Re-run Day-0 current contract.

F2. Confirm package rules still match the repos.

F3. Confirm wallet, hotkey, netuid, and slot behavior.

F4. Confirm rollback package.

F5. Confirm no calibration regression.

F6. Confirm no private-holdout risk signal from validation slices.

F7. Push only if the candidate beats the current deployed/rollback package by a meaningful margin.

## 15. Block A Progress Now Completed

The first Block A hardening pass is now implemented.

Completed:

1. Built `sn34_discriminator/src/sn34disc/verification/current_contract.py`.
2. Wrote latest contract report: `sn34_discriminator/artifacts/reports/current_contract_latest.json`.
3. Hardened package module loading so each offline test imports `model.py` fresh.
4. Added socket/network blocking during offline package tests.
5. Added fp32 and bf16 offline package test paths.
6. Added no-NaN/no-Inf checks for both dtype paths.
7. Expanded logit parity to include `max_abs_diff`, `mean_abs_diff`, `prediction_agreement`, `dtype`, `tolerance`, and `status`.
8. Added bf16 parity check with `5e-3` tolerance.
9. Wired parity reports into `scripts/preflight_image.sh`.
10. Added cross-split leakage reporting by SHA256 and pHash.
11. Strengthened sampler options for label balance, generator balance, dataset cap, and GAS-week targeting.
12. Added focal loss and label-smoothing capable forensic loss.
13. Added golden-logits regression fixture support to offline package tests.
14. Created golden fixture for smoke package: `sn34_discriminator/packages/image_detector_dino_smoke/golden_logits.json`.
15. Added optional MLflow hooks to `train_frozen_probe.py` behind `--enable-mlflow`.
16. Built real offline DINOv3-B frozen-probe package exporter.
17. Exported proof DINOv3-B package with local bundled backbone weights.
18. Validated proof DINOv3-B package imports.
19. Ran proof DINOv3-B offline package inference with network blocked.
20. Created proof DINOv3-B package ZIP and manifest.

Verification passed:

- current contract verifier: `pass`
- Python compile check: `pass`
- Step 6 metric tests: `pass`
- package preflight: `pass`
- fp32 logit parity: `pass`
- bf16 logit parity: `pass`
- proof split leakage check: `pass`
- golden-logits regression: `pass`
- training CLI exposes `--enable-mlflow`: `pass`
- DINOv3-B offline package export: `pass`
- DINOv3-B import validation: `pass`
- DINOv3-B offline fp32 batch-1 test: `pass`
- DINOv3-B offline bf16 batch-1 test: `pass`
- DINOv3-B ZIP creation: `pass`

Generated reports:

- `sn34_discriminator/artifacts/reports/current_contract_latest.json`
- `sn34_discriminator/artifacts/reports/image_detector_dino_smoke_offline.json`
- `sn34_discriminator/artifacts/reports/image_detector_dino_smoke_parity_fp32.json`
- `sn34_discriminator/artifacts/reports/image_detector_dino_smoke_parity_bf16.json`
- `sn34_discriminator/artifacts/reports/proof_balanced_image_splits_dedupe_latest.json`
- `sn34_discriminator/packages/image_detector_dino_smoke/golden_logits.json`
- `sn34_discriminator/src/sn34disc/packaging/export_dinov3_frozen_package.py`
- `sn34_discriminator/docs/runbooks/offline_dino_package.md`
- `sn34_discriminator/packages/image_detector_dinov3_b_frozen_probe/`
- `sn34_discriminator/artifacts/reports/image_detector_dinov3_b_frozen_probe_export.json`
- `sn34_discriminator/artifacts/reports/image_detector_dinov3_b_frozen_probe_imports.json`
- `sn34_discriminator/artifacts/reports/image_detector_dinov3_b_frozen_probe_offline_fp32_b1.json`
- `sn34_discriminator/artifacts/reports/image_detector_dinov3_b_frozen_probe_offline_bf16_b1.json`
- `sn34_discriminator/artifacts/packages/image_detector_dinov3_b_frozen_probe.zip`
- `sn34_discriminator/artifacts/packages/image_detector_dinov3_b_frozen_probe_manifest.json`

Still remaining inside Block A:

- Add LoRA-merge parity once a LoRA candidate exists.

The real offline DINO package path is now proven for DINOv3-B proof package.

The proof package is still not push-ready because the synthetic coverage gate blocks serious training and push.

MLflow note:

- `mlflow` is not installed locally right now.
- The code supports MLflow when installed on this machine or a rented GPU box.
- Use `--enable-mlflow` only after installing `mlflow`.

## 16. Immediate Next Work

The next implementation work is the rest of Block A.

Recommended first three tasks:

1. Start broader candidate data build.
2. Rebuild candidate train, validation, and calibration splits.
3. Rerun DINOv3-B/L on candidate data.

After that:

4. Start broader data build.
5. Rebuild candidate splits.
6. Rerun DINOv3-B/L on candidate data.

## 17. What Is Not Missing Anymore

The project is no longer only planning.

We have real code, real data artifacts, real GASBench execution, real DINOv3-B loading, real frozen-probe training, real evaluation, and real calibration.

What is missing is scale, hardening, breadth, and operational rehearsal.

That is the correct stage for this project.
