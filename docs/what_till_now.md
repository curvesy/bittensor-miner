# What We Have Done So Far

Date: 2026-04-27

Project root: `/home/sina/projects/BitMind_discriminator`

Working project: `sn34_discriminator/`

## 1. Ground Truth Verified

We used the four final planning documents as the operating plan:

- `docs/how_todos.md`
- `docs/plan_final.md`
- `docs/architecture_final.md`
- `docs/todos_final.md`

We also checked the local cloned repositories:

- `bitmind-subnet`
- `gasbench`

The current local contract is:

- Submitted discriminator models use Safetensors format.
- A package contains `model_config.yaml`, `model.py`, and one or more `*.safetensors` files.
- `model.py` must define `load_model(weights_path, num_classes=2, **kwargs)`.
- Image input is uint8 tensor `[B, 3, H, W]`.
- Image output is raw logits `[B, 2]`.
- Class `0` is real.
- Class `1` is synthetic.
- Semisynthetic content maps to binary synthetic label `1`.
- ONNX notes are stale for current submission work.
- PEFT/LoRA can be used during training, but submitted package must not import `peft`.
- Submitted package must avoid blocked imports such as `os`, `sys`, `subprocess`, `requests`, `pickle`, `multiprocessing`, `eval`, and `exec`.
- GASBench scoring uses MCC and Brier.
- SN34 score uses `alpha=1.2` for MCC and `beta=1.8` for Brier.

## 2. Environment Findings

Local Python:

- `python3`: available.
- `python`: not available on PATH.

Core installed packages:

- `torch 2.10.0+cu128`
- `safetensors 0.7.0`
- `PyYAML 6.0.2`
- `numpy 2.4.3`
- `pandas 2.2.3`
- `pyarrow 22.0.0`
- `imagehash 4.3.2`
- `huggingface_hub 1.8.0`
- `datasets 4.8.3`
- `scikit-learn 1.8.0`
- `torchmetrics 1.8.2`

Installed during setup:

- `decord`
- `soundfile`
- `modelscope`

GPU:

- GASBench detected `NVIDIA GeForce RTX 3070 Laptop GPU` when run outside the restricted sandbox.

Network:

- Normal sandbox DNS failed for Hugging Face and Google.
- Network-enabled command execution resolved Hugging Face and allowed GASBench downloads.
- The DNS issue was an execution sandbox restriction, not a project bug.

Storage:

- `/data/sn34` was not writable.
- We used project-local fallback storage:
  `sn34_discriminator/.local_data/sn34/`

## 3. Step 1 Completed: Day-0 Verification

Created Day-0 reports under:

`sn34_discriminator/artifacts/reports/`

Important reports:

- `day0_environment.md`
- `day0_versions.json`
- `day0_allowed_imports.json`
- `day0_dataset_counts.json`
- `day0_safetensors_spec.md`
- `current_contract.json`
- `day0_gascli_push_help.txt`
- `day0_gascli_perf_help.txt`
- `day0_gasbench_run_help.txt`
- `day0_gasbench_download_help.txt`

Confirmed:

- Safetensors package format.
- Binary output contract.
- Semisynthetic-to-synthetic mapping.
- GASBench score formula.
- Import allowlist and blocklist.
- GASBench/BitMind command shapes.

Known Day-0 unresolved items:

- DINOv3 Hugging Face license acceptance still needs to be verified before DINO training.
- Mainnet push behavior and `submissions_max` must be verified from a live upload response later.

## 4. Step 2 Completed: Project Scaffold

Created project:

`sn34_discriminator/`

Core directories:

- `src/sn34disc/`
- `src/sn34disc/data/`
- `src/sn34disc/models/`
- `src/sn34disc/training/`
- `src/sn34disc/evaluation/`
- `src/sn34disc/calibration/`
- `src/sn34disc/packaging/`
- `src/sn34disc/benchmark/`
- `src/sn34disc/monitoring/`
- `src/sn34disc/verification/`
- `configs/`
- `packages/`
- `artifacts/`
- `artifacts/manifests/`
- `artifacts/packages/`
- `artifacts/benchmarks/`
- `artifacts/reports/`
- `artifacts/registries/`
- `artifacts/calibration/`
- `metadata/`
- `docs/runbooks/`
- `docs/data_cards/`

Created project files:

- `README.md`
- `pyproject.toml`
- `.env.example`
- `.gitignore`

Created registries:

- `data_registry.jsonl`
- `model_registry.jsonl`
- `experiment_registry.jsonl`
- `package_registry.jsonl`
- `benchmark_registry.jsonl`
- `submission_registry.jsonl`

Created initial configs for:

- image data tiers
- video data tiers
- audio data tiers
- image smoke package
- DINO smoke/frozen/LoRA/two-expert train configs
- GASBench debug/small/full/gasstation-only configs

Created runbooks for:

- Day-0 verification
- package preflight
- mainnet push
- rollback
- weekly refresh
- GPU rental
- error analysis
- human vertical
- video phase
- audio phase

## 5. Step 3 Completed: Package Smoke Path

Created smoke image package:

`sn34_discriminator/packages/image_detector_dino_smoke/`

Files:

- `model_config.yaml`
- `model.py`
- `model.safetensors`

Purpose:

- Prove package loading.
- Prove Safetensors loading.
- Prove uint8 `[B, 3, H, W]` input.
- Prove `[B, 2]` logits output.
- Prove import safety.
- Prove GASBench can load and run our package.

This is not a real model and must not be pushed.

## 6. Step 4 Completed: Package Tools

Implemented package tooling under:

`sn34_discriminator/src/sn34disc/packaging/`

Modules:

- `common.py`
- `validate_imports.py`
- `test_offline_package.py`
- `check_logit_parity.py`
- `export_safetensors.py`
- `render_model_config.py`
- `render_model_py.py`
- `zip_package.py`
- `package_manifest.py`

Implemented scripts:

- `scripts/preflight_image.sh`
- `scripts/run_gasbench_image.sh`

The preflight script now:

- validates imports
- runs offline package test
- creates ZIP
- creates package manifest

Validation passed:

- Import validation passed.
- Offline package test passed.
- Logit parity passed with `max_abs_diff=0.0`.
- ZIP was generated.
- Package manifest was generated.

Package artifact:

- `sn34_discriminator/artifacts/packages/image_detector_dino_smoke.zip`

Manifest artifact:

- `sn34_discriminator/artifacts/packages/image_detector_dino_smoke_manifest.json`

Registered:

- `artifacts/registries/package_registry.jsonl`

## 7. GASBench Debug Run Completed

Initial issue:

- GASBench debug returned `0` samples because network was blocked and the GASBench cache was empty.

Fix:

- Ran with network permission.
- Downloaded GAS-Station image debug cache.
- Used `--num-weeks 2` because current week `2026W18` had no parquet files and previous week `2026W17` had data.
- Reran GASBench with `--download-latest-gasstation-data`.

Successful result:

- Results path: `sn34_discriminator/artifacts/benchmarks/image_20260427_015004/results.json`
- Records path: `sn34_discriminator/artifacts/benchmarks/image_20260427_015004/records.parquet`
- Total samples: `58`
- Accuracy: `100.00%`
- Binary Brier: `0.1366`
- SN34 score: `0.3238`

Important interpretation:

- This score is not meaningful model quality.
- The debug set is tiny and all synthetic.
- The result proves package/data/GASBench execution works.

Registered:

- `artifacts/registries/benchmark_registry.jsonl`

## 8. Step 5 Completed: Data Audit And Manifest Base

Implemented data modules under:

`sn34_discriminator/src/sn34disc/data/`

Modules:

- `common.py`
- `read_gasbench_configs.py`
- `build_manifest.py`
- `dedupe_images.py`
- `sample_balanced.py`
- `provenance_extractor.py`
- `download_hf.py`
- `audit_priority_sources.py`

Implemented script:

- `scripts/build_step5_data.sh`

Generated GASBench dataset audit:

- `artifacts/manifests/gasbench_dataset_audit.parquet`
- `artifacts/reports/gasbench_dataset_audit.json`

Audit result:

- Total GASBench dataset config rows: `397`
- Audio rows: `106`
- Image rows: `153`
- Video rows: `138`
- General vertical rows: `335`
- Human vertical rows: `62`
- Real rows: `200`
- Synthetic rows: `174`
- Semisynthetic rows: `23`

Generated Tier-0 GAS-Station image manifest:

- `artifacts/manifests/tier0_gasstation_images_manifest.parquet`
- `artifacts/reports/tier0_gasstation_images_manifest.json`

Current Tier-0 manifest:

- Rows: `58`
- Week: `2026W17`
- Label: synthetic binary `1`
- Includes generator metadata when available.
- Includes local path.
- Includes SHA256.
- Includes width and height.
- Includes GAS-Station week.
- Includes generator hotkey and UID when available.

Generated dedupe manifest:

- `artifacts/manifests/tier0_gasstation_images_manifest_deduped.parquet`
- `artifacts/reports/tier0_gasstation_images_dedupe.json`

Dedupe result:

- Exact duplicate rows: `0`
- pHash duplicate rows: `0`
- Missing pHash: `0`

Generated provenance manifest:

- `artifacts/manifests/tier0_gasstation_images_manifest_provenance.parquet`
- `artifacts/reports/tier0_gasstation_images_provenance.json`

Current provenance status:

- `c2pa-python` is not installed.
- Provenance extraction is offline-only.
- Submitted model must never import C2PA.

Generated sample manifest:

- `artifacts/manifests/tier0_gasstation_images_sample.parquet`
- `artifacts/reports/tier0_gasstation_images_sample.json`

Current sample manifest:

- Rows: `58`
- All synthetic.
- Enough for pipeline proof only.
- Not enough for training or calibration.

Generated priority Hugging Face source audit:

- `artifacts/manifests/priority_hf_source_audit.parquet`
- `artifacts/reports/priority_hf_source_audit.json`

Priority audit result:

- `13/13` first-wave datasets responded as available from Hugging Face metadata.
- No metadata query errors.
- No gated datasets reported by that metadata query.

Priority datasets audited:

- `gasstation/gs-images-v3`
- `nlphuji/flickr30k`
- `drawthingsai/megalith-10m`
- `bitmind/bm-eidon-image`
- `bitmind/Dalle-3-1M`
- `bitmind/JourneyDB`
- `bitmind/GenImage_MidJourney`
- `bitmind/klingai-images`
- `bitmind/ideogram-27k`
- `bitmind/face-swap`
- `bitmind/FakeClue`
- `Rapidata/bananamark-dataset`
- `deepfakesMSU/NTIRE-RobustAIGenDetection-val`

Created data card:

- `sn34_discriminator/docs/data_cards/tier0_gasstation_images.md`

Registered:

- `artifacts/registries/data_registry.jsonl`

## 9. Step 6 Completed: Metrics, Evaluation, And Calibration Base

Implemented evaluation modules:

- `src/sn34disc/evaluation/metrics.py`
- `src/sn34disc/evaluation/reports.py`

Implemented training loss:

- `src/sn34disc/training/losses.py`

Implemented calibration:

- `src/sn34disc/calibration/logit_calibrator.py`

Implemented scripts:

- `scripts/build_step6_eval.sh`
- `scripts/test_step6_metrics.py`

Metrics implemented:

- accuracy
- balanced accuracy
- binary MCC
- Brier score on synthetic probability
- binary cross entropy
- exact SN34 score with `alpha=1.2` and `beta=1.8`
- ECE
- real false-positive rate
- synthetic false-negative rate
- semisynthetic false-negative rate
- reliability table
- per-dataset metrics
- per-media-type metrics
- per-generator metrics
- per-GAS-week metrics
- failure parquet

Training loss implemented:

- `brier_loss`
- `ce_plus_brier_loss`

Calibration implemented:

- `LogitCalibrator`
- temperature parameter
- optional two-class bias
- output as Safetensors

Important calibration guard:

- Calibration now requires both real label `0` and synthetic label `1`.
- Calibration is skipped if a split contains only one class.
- This prevents fake calibration wins on all-synthetic or all-real debug subsets.

Step 6 outputs:

- `artifacts/reports/step6_smoke_eval_report.json`
- `artifacts/reports/step6_smoke_calibration_report.json`
- `artifacts/benchmarks/step6_smoke_reliability.parquet`
- `artifacts/benchmarks/step6_smoke_failures.parquet`
- `artifacts/calibration/step6_smoke_calibrator.safetensors`

Metric validation:

- Local MCC matched GASBench exactly.
- Local Brier matched GASBench exactly.
- Local SN34 matched GASBench exactly.
- Local binary cross entropy matched GASBench exactly.

Smoke eval result:

- Total: `58`
- Accuracy: `1.0`
- MCC: `0.0`
- Brier: `0.13662312554511508`
- SN34: `0.3238232499019294`
- ECE: `0.3686280425252586`

Calibration result:

- Status: `skipped_insufficient_class_coverage`
- Reason: calibration requires both real label `0` and synthetic label `1`
- Unique labels present: `[1]`

Registered:

- `artifacts/registries/experiment_registry.jsonl`

## 10. Current State

The project now has:

- verified SN34/GASBench contract
- clean project scaffold
- package smoke path
- package preflight tooling
- real GASBench debug execution
- local GAS-Station cache
- data audit pipeline
- local manifest pipeline
- dedupe pipeline
- priority HF source audit
- metrics matching GASBench exactly
- calibration base with safety guard

The project does not yet have:

- balanced real/synthetic training data downloaded
- real validation split
- real calibration split
- DINOv3 weights accepted/downloaded
- DINOv3 frozen probe
- DINOv3 package
- real model training
- GASBench small pass
- mainnet push

## 11. Current Main Blocker

The local data currently indexed is only:

- `58` GAS-Station synthetic images

That is enough for package and metric proof.

It is not enough for:

- model training
- calibration
- MCC evaluation
- real validation
- push decision

The next real work is to build a small balanced image dataset slice:

- real images
- synthetic images
- semisynthetic or hard-case images if feasible

Then rebuild:

- train manifest
- validation manifest
- calibration manifest

Only after that should DINO frozen-probe training start.

## 12. Recommended Next Step

Next step should be a small balanced data slice, not GPU rental yet.

Minimum next data target:

- `1000` real images
- `1000` synthetic images
- optional `200` semisynthetic/hard-case images

Preferred sources:

- real: `nlphuji/flickr30k`, `bitmind/bm-eidon-image`, or a small sample from `drawthingsai/megalith-10m`
- synthetic: `gasstation/gs-images-v3`, `bitmind/ideogram-27k`, `bitmind/klingai-images`
- semisynthetic/hard: `bitmind/face-swap`, `bitmind/FakeClue`, `Rapidata/bananamark-dataset`

After that:

1. Build balanced train/validation/calibration manifests.
2. Verify no train-validation leakage using SHA256 and pHash.
3. Run baseline data statistics.
4. Accept DINOv3 license on Hugging Face.
5. Build frozen DINOv3-B or DINOv3-L feature/probe path.
6. Train/evaluate on the balanced slice.
7. Calibrate on the calibration split.
8. Package only after metrics are meaningful.

## 13. Do Not Do Yet

Do not push the smoke package.

Do not rent H100/A100 yet.

Do not start DINOv3 full fine-tuning yet.

Do not calibrate on one-class data.

Do not trust the smoke benchmark score as model quality.

Do not build ONNX paths.

Do not add PEFT to submitted package code.

Do not skip package preflight for any future model.

## 14. Synthetic Coverage Gate Added

The project now has an explicit synthetic coverage gate:

- `sn34_discriminator/docs/runbooks/synthetic_coverage_gate.md`
- `sn34_discriminator/artifacts/reports/synthetic_coverage_gate.json`

Current proof data is allowed for local pipeline testing only.

Current proof data is blocked for serious training and mainnet push because pure synthetic diversity is too low.

Before serious training, build a broader dataset with at least:

- `>= 5000` real images
- `>= 5000` pure synthetic images
- `>= 1000` semisynthetic or hard-case images
- `>= 5` synthetic generator families
- `>= 2` GAS-Station weeks when available

## 15. Clean DINOv3-B Frozen Probe Completed

A clean one-epoch DINOv3-B frozen-probe run completed on the proof balanced slice.

Run directory:

- `sn34_discriminator/runs/experiments/frozen_probe_dinov3_b_clean`

Main artifacts:

- `frozen_probe_head.safetensors`
- `train_report.json`
- `best_val_records.parquet`
- `best_calibration_records.parquet`
- `sn34_discriminator/artifacts/calibration/frozen_probe_dinov3_b_clean_calibrator.safetensors`
- `sn34_discriminator/artifacts/reports/frozen_probe_dinov3_b_clean_calibration.json`

Validation metrics before calibration:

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

This proves the DINO frozen-probe path is real and working locally.

This does not prove mainnet readiness.

The current proof split is still blocked for serious training and push because synthetic coverage is too narrow.

## 16. Remaining Work After Proof DINO

Immediate remaining work:

1. Build broader pure synthetic coverage.
2. Rebuild balanced train, validation, and calibration manifests.
3. Rerun dedupe and leakage checks across all splits.
4. Train DINOv3-B and DINOv3-L frozen probes on the broader candidate slice.
5. Calibrate only on balanced calibration data.
6. Package only after deciding whether the package will bundle backbone weights or use an allowed offline architecture.
7. Run import validator, offline package test, logit parity, GASBench debug, GASBench small, and GAS-Station-only.
8. Decide push or no-push only after rollback package and slot behavior are confirmed.

The next real blocker is data breadth, not GPU rental.

## 17. Block A Hardening Pass Completed

Implemented the first Block A plumbing hardening pass.

New verifier:

- `sn34_discriminator/src/sn34disc/verification/current_contract.py`
- `sn34_discriminator/artifacts/reports/current_contract_latest.json`

Package hardening:

- Fresh `model.py` import per offline test.
- Socket/network blocking during offline package test.
- fp32 offline test path.
- bf16 offline test path.
- no-NaN/no-Inf checks.
- preflight now runs fp32 and bf16 logit parity.
- package manifest now receives parity report fields.
- offline package test now supports golden-logits regression.
- smoke package now has `golden_logits.json`.

Parity report fields now include:

- `max_abs_diff`
- `mean_abs_diff`
- `prediction_agreement`
- `dtype`
- `tolerance`
- `status`

Data hardening:

- `dedupe_images.py` now supports cross-split leakage checks by SHA256 and pHash.
- `sample_balanced.py` now has options for label balance, generator-family balance, dataset cap, and GAS-week target.

Training loss hardening:

- Added focal loss.
- Added label-smoothing support.
- Added `forensic_loss` combining CE, Brier, and optional focal loss.

Training tracking:

- Added optional MLflow hooks to `train_frozen_probe.py`.
- Training accepts `--enable-mlflow`.
- Local environment does not currently have `mlflow` installed.
- The hook is ready for a rented GPU machine or later local install.

Offline DINO package path:

- Added `sn34_discriminator/src/sn34disc/packaging/export_dinov3_frozen_package.py`.
- Added `sn34_discriminator/docs/runbooks/offline_dino_package.md`.
- Exported proof package: `sn34_discriminator/packages/image_detector_dinov3_b_frozen_probe/`.
- Bundled `config.json`, `preprocessor_config.json`, `backbone.safetensors`, `head.safetensors`, `model.py`, and `model_config.yaml`.
- Created ZIP: `sn34_discriminator/artifacts/packages/image_detector_dinov3_b_frozen_probe.zip`.
- Created manifest: `sn34_discriminator/artifacts/packages/image_detector_dinov3_b_frozen_probe_manifest.json`.
- Registered package artifact in `package_registry.jsonl`.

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
- DINOv3-B offline fp32 batch-1 test with network blocked: `pass`
- DINOv3-B offline bf16 batch-1 test with network blocked: `pass`
- DINOv3-B ZIP and manifest creation: `pass`

Remaining Block A items:

1. Add LoRA-merge parity once LoRA exists.

Block A is otherwise complete enough to move into broader candidate data work.

The proof DINO package is still not mainnet-ready because the synthetic coverage gate blocks serious training and push.
