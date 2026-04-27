# BitMind SN34 Discriminator Plan V2 Complete

## V3 Upgrade Note
This file was upgraded after reviewing `docs/whatismiss.md`.
The first version was strategically correct but not implementation-grade enough.
This version keeps the original direction and adds concrete build artifacts, exact scripts, exact configs, exact commands, precise data handling, model gates, and operational automation.
The plan now treats the miner as a 2026 production ML system, not only a training idea.
The most important additions are:
1. LoRA-first DINOv3 adaptation for the first competitive model.
2. A frozen-backbone and linear-probe baseline before expensive tuning.
3. Brier-aware training and calibration because SN34 score heavily rewards calibration.
4. A structured 4-level distortion curriculum instead of generic augmentation.
5. HEDGE-style multi-route ensemble as the V2/V3 target.
6. A model registry, data registry, and benchmark registry.
7. On-chain and `gascli d perf` monitoring after push.
8. A real Day 1 to Day 30 execution schedule with file-level tasks.
9. A concrete data acquisition plan covering GASBench public config sources.
10. A strict push/no-push decision system.

## V3 Research Update
The 2026 image-forensics research direction supports DINOv3 as the main image backbone.
The April 2026 paper "DINOv3 Beats Specialized Detectors" reports DINOv3 with LoRA adaptation as a strong baseline for image forensics and says LoRA outperformed full fine-tuning across tested backbone scales in that setup.
That paper is localization-focused, not exactly SN34 binary classification, so use it as strong guidance rather than proof that LoRA always wins on SN34.
The November 2025 paper "Rethinking Cross-Generator Image Forgery Detection through DINOv3" supports the value of frozen DINOv3 representations and small linear probes for cross-generator generalization.
The NTIRE 2026 challenge report supports multi-DINOv3, high-resolution, distortion-robust ensembles for robust AI-generated image detection.
The HEDGE 2026 paper supports structured heterogeneity: staged DINOv3 route, high-resolution route, and MetaCLIP2 route with logit fusion.
For this project, the practical conclusion is:
Start with frozen DINOv3 + linear probe.
Then move to DINOv3 + LoRA.
Then add a second DINOv3 robustness/high-resolution expert.
Then optionally add a heterogeneous CLIP/MetaCLIP branch if runtime allows.
Do not start with full fine-tuning unless LoRA and partial tuning fail.
Do not start with a giant 7B model unless you can afford the training and benchmark runtime.
Use DINOv3-Large as the realistic first serious model.
Use DINOv3-Huge or 7B only as later rented-GPU experiments.

## V3 Specific System Architecture
The project should be built as a model factory with six subsystems.
Subsystem 1 is data acquisition.
Subsystem 2 is manifest and deduplication.
Subsystem 3 is training.
Subsystem 4 is calibration and evaluation.
Subsystem 5 is packaging and submission.
Subsystem 6 is monitoring and weekly refresh.
Every subsystem should write artifacts to disk.
Every artifact should be versioned.
Every model should be reproducible from configs and manifests.
Every benchmark result should point back to the model package and data manifest.
No manual one-off notebook should be required for a normal retrain cycle.

## V3 Exact Project Tree
Create the project tree below.
Use this tree before training the first serious model.

```text
sn34_discriminator/
├── README.md
├── pyproject.toml
├── .env.example
├── configs/
│   ├── data/
│   │   ├── image_tier0_gasstation.yaml
│   │   ├── image_tier1_core.yaml
│   │   ├── image_tier2_broad.yaml
│   │   ├── video_tier1_core.yaml
│   │   └── audio_tier1_core.yaml
│   ├── train/
│   │   ├── image_v0_tiny.yaml
│   │   ├── image_v1_frozen_probe.yaml
│   │   ├── image_v15_dinov3_lora.yaml
│   │   ├── image_v2_two_expert.yaml
│   │   └── image_v3_hedge_route.yaml
│   ├── model/
│   │   ├── package_image_288.yaml
│   │   ├── package_image_448.yaml
│   │   └── package_video_16f.yaml
│   └── benchmark/
│       ├── gasbench_debug.yaml
│       ├── gasbench_small.yaml
│       ├── gasbench_full.yaml
│       └── gasbench_gasstation_only.yaml
├── src/
│   ├── sn34disc/
│   │   ├── __init__.py
│   │   ├── data/
│   │   │   ├── build_manifest.py
│   │   │   ├── download_hf.py
│   │   │   ├── dedupe_images.py
│   │   │   ├── sample_balanced.py
│   │   │   └── transforms.py
│   │   ├── models/
│   │   │   ├── dinov3_binary.py
│   │   │   ├── dinov3_lora.py
│   │   │   ├── two_expert_image.py
│   │   │   ├── hedge_image.py
│   │   │   └── calibrator.py
│   │   ├── training/
│   │   │   ├── train_image.py
│   │   │   ├── losses.py
│   │   │   ├── metrics.py
│   │   │   ├── validate.py
│   │   │   └── hard_negative_mining.py
│   │   ├── packaging/
│   │   │   ├── export_safetensors.py
│   │   │   ├── render_model_py.py
│   │   │   ├── render_model_config.py
│   │   │   └── zip_package.py
│   │   ├── benchmark/
│   │   │   ├── run_gasbench.py
│   │   │   ├── parse_results.py
│   │   │   └── compare_runs.py
│   │   └── monitoring/
│   │       ├── gascli_perf.py
│   │       ├── metagraph_snapshot.py
│   │       └── weekly_report.py
├── scripts/
│   ├── 00_setup_env.sh
│   ├── 01_make_dirs.sh
│   ├── 02_build_image_manifest.sh
│   ├── 03_train_image_v1.sh
│   ├── 04_calibrate_image.sh
│   ├── 05_package_image.sh
│   ├── 06_gasbench_image.sh
│   ├── 07_push_image.sh
│   └── 08_weekly_refresh.sh
├── packages/
│   ├── image_detector_v0/
│   ├── image_detector_v1/
│   └── image_detector_v2/
├── artifacts/
│   ├── manifests/
│   ├── checkpoints/
│   ├── calibration/
│   ├── packages/
│   ├── benchmarks/
│   ├── reports/
│   └── registry/
└── docs/
    ├── model_cards/
    ├── data_cards/
    └── runbooks/
```

## V3 Environment Variables
Create `.env.example`.
It should define `SN34_ROOT=/home/sina/projects/BitMind_discriminator`.
It should define `BITMIND_REPO=/home/sina/projects/BitMind_discriminator/bitmind-subnet`.
It should define `GASBENCH_REPO=/home/sina/projects/BitMind_discriminator/gasbench`.
It should define `PROJECT_ROOT=/home/sina/projects/BitMind_discriminator/sn34_discriminator`.
It should define `DATA_ROOT=/data/sn34`.
It should define `HF_HOME=/data/sn34/hf_cache`.
It should define `HF_DATASETS_CACHE=/data/sn34/hf_cache/datasets`.
It should define `HUGGINGFACE_HUB_CACHE=/data/sn34/hf_cache/hub`.
It should define `GASBENCH_CACHE=/data/sn34/gasbench_cache`.
It should define `WALLET_NAME=`.
It should define `WALLET_HOTKEY=`.
It should define `NETUID=34`.
It should define `CHAIN_ENDPOINT=finney`.
Do not commit real wallet secrets.
Do not commit Hugging Face tokens.
Load secrets from local environment only.

## V3 Day 1 Deliverables
Day 1 deliverable 1 is a working BitMind CLI.
Day 1 deliverable 2 is a working GASBench CLI.
Day 1 deliverable 3 is a valid V0 Safetensors image package.
Day 1 deliverable 4 is a successful `gasbench --debug` run.
Day 1 deliverable 5 is a written environment report.
No training should start until V0 package mechanics work.

## V3 Day 1 Commands
Run `cd /home/sina/projects/BitMind_discriminator/bitmind-subnet`.
Run `./install.sh --no-system-deps`.
Run `source .venv/bin/activate`.
Run `gascli --help`.
Run `gascli d push --help`.
Run `gascli d perf --help`.
Run `cd /home/sina/projects/BitMind_discriminator/gasbench`.
Run `pip install -e .`.
Run `gasbench --help`.
Run `gasbench run --help`.
Run `cd /home/sina/projects/BitMind_discriminator`.
Run `mkdir -p sn34_discriminator`.
Run the future script `scripts/01_make_dirs.sh`.
Create V0 package under `sn34_discriminator/packages/image_detector_v0`.
Run `gasbench run --image-model sn34_discriminator/packages/image_detector_v0 --debug --cache-dir /data/sn34/gasbench_cache --results-dir sn34_discriminator/artifacts/benchmarks`.

## V3 V0 Package Specification
V0 exists only to validate packaging.
V0 should be a tiny CNN.
V0 should not be pushed.
V0 should be fast.
V0 should use `model_config.yaml`.
V0 should use `model.py`.
V0 should use `model.safetensors`.
V0 should output `[B, 2]` logits.
V0 should normalize `uint8` input internally.
V0 should define `load_model(weights_path, num_classes=2)`.
V0 should have no blocked imports.
V0 should use only `torch`, `torch.nn`, and `safetensors.torch`.
V0 should pass `gasbench --debug`.

## V3 Day 2 Deliverables
Day 2 deliverable 1 is an image dataset manifest.
Day 2 deliverable 2 is a small curated train split.
Day 2 deliverable 3 is a small curated validation split.
Day 2 deliverable 4 is a frozen DINOv3 feature baseline or linear probe plan.
Day 2 deliverable 5 is local metric code matching SN34 formula.
Do not train LoRA until the manifest and metrics are correct.

## V3 Data Manifest Schema
Every row in the image manifest must include `sample_id`.
Every row must include `local_path` or resolvable remote reference.
Every row must include `dataset_name`.
Every row must include `dataset_repo`.
Every row must include `source_format`.
Every row must include `media_type_original`.
Every row must include `label_binary`.
Every row must include `split`.
Every row must include `sha256` if file is local.
Every row should include `phash` for images.
Every row should include `width`.
Every row should include `height`.
Every row should include `file_size_bytes`.
Every row should include `hf_revision` if known.
Every row should include `gasstation_iso_week` if available.
Every row should include `generator_hotkey` if available.
Every row should include `generator_model` if available.
Every row should include `created_at` if available.
Every row should include `license_note` if available.

## V3 Data Manifest Example
Use Parquet as the primary manifest format.
Use CSV only for inspection.
Use JSONL only for streaming logs.

```text
sample_id: image::gasstation-generated-images::000000123
local_path: /data/sn34/raw/image/gasstation/gs-images-v3/...
dataset_name: gasstation-generated-images
dataset_repo: gasstation/gs-images-v3
source_format: parquet
media_type_original: synthetic
label_binary: 1
split: train
sha256: ...
phash: ...
width: 1024
height: 1024
hf_revision: ...
gasstation_iso_week: 2026-W17
generator_hotkey: ...
generator_model: ...
```

## V3 Day 2 Data Pull Order
First pull `gasstation/gs-images-v3`.
Second pull `nlphuji/flickr30k`.
Third pull `bitmind/Dalle-3-1M`.
Fourth pull `bitmind/JourneyDB`.
Fifth pull `bitmind/face-swap`.
Sixth pull `bitmind/bm-eidon-image`.
Seventh pull `drawthingsai/megalith-10m`.
Eighth pull `bitmind/GenImage_MidJourney`.
Ninth pull `bitmind/klingai-images`.
Tenth pull `bitmind/ideogram-27k`.
Stop after enough data for first training run.
Do not wait for all 104 image datasets to download before training.
Build the pipeline with a small but diverse set first.

## V3 Initial Image Dataset Caps
For V1, cap `gasstation/gs-images-v3` at 50000 samples.
For V1, cap real data at 50000 samples.
For V1, cap non-GAS synthetic data at 50000 samples.
For V1, cap semisynthetic data at 10000 to 25000 samples if available.
For V1, validation should have at least 5000 samples.
For V1, validation should include at least 1000 GAS-Station samples.
For V1, validation should include at least 1000 real samples.
For V1, validation should include at least 1000 non-GAS synthetic samples.
For V1, validation should include semisynthetic if available.
Increase caps only after V1 trains correctly.

## V3 Day 3 Deliverables
Day 3 deliverable 1 is a frozen DINOv3 baseline.
Day 3 deliverable 2 is local validation metrics.
Day 3 deliverable 3 is one checkpoint.
Day 3 deliverable 4 is a model card draft.
Day 3 deliverable 5 is a failure report.
This model may be weak.
The purpose is to prove DINOv3 features and metrics.

## V3 Frozen DINOv3 Baseline
Freeze the DINOv3 backbone.
Train only a binary linear or MLP head.
Use pooled features from CLS and/or patch-average tokens.
Use binary cross entropy or cross entropy.
Use balanced sampler.
Use moderate augmentation only.
Train for 1 to 3 epochs.
Save checkpoint.
Evaluate on validation splits.
Compute MCC.
Compute Brier.
Compute SN34 approximation.
Compute per-dataset accuracy.
Use this as V1.0 baseline.

## V3 Day 4 Deliverables
Day 4 deliverable 1 is DINOv3 + LoRA training.
Day 4 deliverable 2 is Brier-aware loss.
Day 4 deliverable 3 is robust validation.
Day 4 deliverable 4 is hard-negative mining output.
Day 4 deliverable 5 is V1.5 candidate checkpoint.

## V3 LoRA Strategy
Use LoRA for the first competitive DINOv3 adaptation.
Use frozen base weights.
Train LoRA adapters and the classification head.
Start with LoRA rank 16 or 32.
Start with LoRA alpha 32 or 64.
Apply LoRA to attention projection layers first.
Do not LoRA every layer until runtime and memory are understood.
Save adapter weights in a way that can be merged for packaging.
For final package simplicity, prefer merged weights if feasible.
If using PEFT in training, confirm submitted `model.py` can load without forbidden or unavailable behavior.
Avoid relying on training-only PEFT code in the submitted package unless allowed and tested.

## V3 Brier-Aware Loss
Use cross entropy as the base loss.
Add focal loss if easy examples dominate.
Add Brier loss on softmax probability for synthetic class.
Use total loss `loss = ce + lambda_brier * brier + lambda_focal * focal_optional`.
Start with `lambda_brier = 0.25`.
Increase to `0.5` if calibration is poor.
Do not over-optimize Brier at the expense of MCC.
Use validation SN34 score for checkpoint selection.
Use temperature scaling after training regardless of Brier-aware loss.

## V3 Local SN34 Metric
Convert logits to probabilities with softmax.
Use probability of class 1 as synthetic probability.
Compute binary predictions using argmax.
Compute MCC on labels and predictions.
Compute Brier as mean squared error between synthetic probability and binary label.
Normalize MCC as `((MCC + 1) / 2) ** 1.2`.
Normalize Brier as `max(0, (0.25 - Brier) / 0.25) ** 1.8`.
Compute `sn34 = sqrt(mcc_norm * brier_norm)`.
Report this at every validation epoch.
Select checkpoints by this metric, not only accuracy.

## V3 Day 5 Deliverables
Day 5 deliverable 1 is the 4-level distortion curriculum.
Day 5 deliverable 2 is V1.6 robustness-trained checkpoint.
Day 5 deliverable 3 is a calibration temperature.
Day 5 deliverable 4 is a calibrated package directory.
Day 5 deliverable 5 is a local benchmark debug result.

## V3 4-Level Distortion Curriculum
Level 0 is clean image.
Level 1 is one light distortion.
Level 2 is one to three moderate distortions.
Level 3 is three to six mixed distortions.
Level 4 is fixed heavy realistic distortions.
Light distortions include JPEG quality 75 to 95.
Light distortions include mild resize.
Light distortions include tiny Gaussian noise.
Moderate distortions include JPEG quality 45 to 85.
Moderate distortions include blur sigma 0.5 to 1.5.
Moderate distortions include random resized crop.
Moderate distortions include downscale-upscale.
Heavy distortions include JPEG quality 25 to 60.
Heavy distortions include blur sigma 1.0 to 3.0.
Heavy distortions include stronger downscale-upscale.
Heavy distortions include color and brightness shifts.
Heavy distortions include crop plus recompression.
Do not use unrealistic corruptions that destroy useful signal.
Expert A trains on Levels 0 through 3.
Expert B trains on Levels 1 through 4.
High-resolution expert trains more on Levels 2 through 4.

## V3 Day 6 Deliverables
Day 6 deliverable 1 is `gasbench --debug` pass.
Day 6 deliverable 2 is `gasbench --small` pass.
Day 6 deliverable 3 is `gasbench --gasstation-only` result.
Day 6 deliverable 4 is `gasbench --full` result if time allows.
Day 6 deliverable 5 is a per-dataset failure table.
Day 6 deliverable 6 is a push decision.

## V3 Gasbench Result Parser
Parse `results.json`.
Parse `records.parquet`.
Extract overall score.
Extract accuracy.
Extract MCC.
Extract Brier.
Extract SN34.
Extract average inference time.
Extract p95 inference time.
Extract per-dataset accuracy.
Extract per-source accuracy.
Extract skipped samples.
Extract errors.
Export `failure_cases.parquet`.
Export `per_dataset_failures.csv`.
Export `score_summary.md`.

## V3 Day 7 Deliverables
Day 7 deliverable 1 is final package ZIP.
Day 7 deliverable 2 is a final preflight benchmark.
Day 7 deliverable 3 is a recorded package hash.
Day 7 deliverable 4 is a push script.
Day 7 deliverable 5 is a monitoring script.
Day 7 deliverable 6 is a go/no-go decision.
Push only on go.

## V3 Preflight Script Behavior
Script name should be `scripts/preflight_image.sh`.
It should verify package directory exists.
It should verify `model_config.yaml` exists.
It should verify `model.py` exists.
It should verify `.safetensors` exists.
It should run `gasbench --debug`.
It should run `gasbench --small`.
It should check `results.json`.
It should fail if benchmark failed.
It should fail if small accuracy is below threshold.
It should fail if Brier is unacceptable.
It should zip the package.
It should compute SHA256 of ZIP.
It should write an artifact registry row.
It should print the exact push command.
It should not push automatically unless `--push` is explicitly passed.

## V3 On-Chain And Network Monitoring
Use `gascli d perf` as the primary performance source.
Record active benchmark run IDs.
Record status values.
Record modality.
Record vertical.
Record SN34 score.
Record MCC.
Record Brier.
Record start time.
Record time since start.
Use Bittensor metagraph snapshots for UID and registration state.
Use Taostats manually or via API only if available and allowed.
Do not overcomplicate on-chain analytics before first push.
After first push, monitor daily.
After every new round, monitor score changes.

## V3 Push Automation Rules
Never push from a training script.
Never push an unregistered artifact.
Never push a model without benchmark records.
Never push if package hash is missing.
Never push if local result is worse than deployed result.
Never push if only accuracy improved but SN34 worsened.
Never push if Brier regressed materially.
Push manually after preflight.
Automate everything before push.
Keep the final push human-approved.

## V3 V2 Two-Expert Build Plan
Expert A is V1.5 LoRA DINOv3-Large at 288.
Expert B is DINOv3-Large at 448 if GPU allows.
Expert B can also be 384 if 448 is too slow.
Expert B trains on harder distortions.
Expert B overweights semisynthetic and GAS-Station.
Both experts output binary logits.
Fusion is weighted logit average.
Initial weights are A `0.55`, B `0.45`.
Tune weights on validation.
Apply temperature scaling after fusion.
Package as one model.
Benchmark runtime before pushing.

## V3 V3 HEDGE-Style Build Plan
Route A is staged DINOv3 detector.
Route A starts from V1.5.
Route A gets data expansion.
Route A gets augmentation escalation.
Route B is high-resolution DINOv3.
Route B focuses on fine-grained artifacts.
Route C is heterogeneous CLIP or MetaCLIP branch.
Route C is added only if package/runtime allows.
Fusion is logit-space weighted average.
Optional gate suppresses outlier branch logits.
Optional gate corrects majority-dominated fusion errors.
This is not a Day 1 system.
This is the month 2 target.

## V3 Data Registry
Create `artifacts/registry/data_registry.parquet`.
Each row should represent a dataset ingestion event.
Record dataset repo.
Record dataset name.
Record modality.
Record media type.
Record source format.
Record HF revision.
Record local path.
Record sample count.
Record downloaded bytes.
Record ingestion time.
Record manifest path.
Record notes.
Never rely on memory for what data was used.

## V3 Model Registry
Create `artifacts/registry/model_registry.jsonl`.
Each row should represent one trained model.
Record model ID.
Record parent model ID.
Record architecture.
Record backbone.
Record resolution.
Record training config path.
Record data manifest path.
Record checkpoint path.
Record calibration path.
Record package path.
Record package hash.
Record local validation metrics.
Record GASBench metrics.
Record push status.
Record network run ID if available.

## V3 Benchmark Registry
Create `artifacts/registry/benchmark_registry.jsonl`.
Each row should represent one benchmark run.
Record run ID.
Record model ID.
Record package path.
Record gasbench mode.
Record command.
Record result directory.
Record started time.
Record finished time.
Record status.
Record accuracy.
Record MCC.
Record Brier.
Record SN34.
Record average inference time.
Record p95 inference time.

## V3 Exact Go/No-Go Thresholds
For V0, go means debug completes.
For V1 internal, go means validation SN34 beats random baseline clearly.
For V1 package, go means debug completes and small completes.
For first push, go means small accuracy is above entrance threshold and Brier is materially better than random.
For competitive push, go means full SN34 improves over previous package.
For weekly push, go means new full or targeted score improves without major Brier regression.
No-go if package fails static requirements.
No-go if inference times are extreme.
No-go if semisynthetic false negatives explode.
No-go if real false positives explode.

## V3 Concrete Week 1 Schedule
Day 1 morning: install and validate CLIs.
Day 1 afternoon: build V0 package.
Day 1 evening: run GASBench debug on V0.
Day 2 morning: build data directories and env file.
Day 2 afternoon: create image manifest builder.
Day 2 evening: ingest small Tier 0 and Tier 1 image data.
Day 3 morning: implement local metrics.
Day 3 afternoon: train frozen DINOv3 probe.
Day 3 evening: validate and write failure report.
Day 4 morning: implement LoRA model.
Day 4 afternoon: train V1.5.
Day 4 evening: run validation and hard negative mining.
Day 5 morning: implement 4-level augmentations.
Day 5 afternoon: train robustness LoRA.
Day 5 evening: temperature-scale and package.
Day 6 morning: run GASBench debug.
Day 6 afternoon: run GASBench small.
Day 6 evening: parse results.
Day 7 morning: run GAS-only or full.
Day 7 afternoon: package final candidate.
Day 7 evening: decide push or hold.

## V3 Concrete Week 2 Schedule
Day 8: fix worst per-dataset failure.
Day 9: expand data with more real domains.
Day 10: expand data with more synthetic generators.
Day 11: retrain LoRA with hard negatives.
Day 12: calibrate and benchmark.
Day 13: package V1.6.
Day 14: push if gates pass.
If V1.6 does not beat V1.5 locally, do not push.

## V3 Concrete Week 3 Schedule
Day 15: start Expert B high-resolution route.
Day 16: train Expert B on hard distortion.
Day 17: validate Expert B separately.
Day 18: implement two-expert package.
Day 19: tune fusion weights.
Day 20: calibrate fused model.
Day 21: GASBench full and decision.

## V3 Concrete Week 4 Schedule
Day 22: monitor network result.
Day 23: pull fresh GAS-Station data.
Day 24: run hard-negative mining from latest local benchmark.
Day 25: retrain best route.
Day 26: benchmark.
Day 27: push if improved.
Day 28: begin video baseline only if image workflow is stable.
Day 29: document all model cards.
Day 30: review economics and next target.

## V3 Specific Data Cards To Write
Write a data card for `gasstation/gs-images-v3`.
Write a data card for core real datasets.
Write a data card for core synthetic datasets.
Write a data card for semisynthetic datasets.
Each data card should list dataset path.
Each data card should list media type.
Each data card should list sample count used.
Each data card should list filtering rules.
Each data card should list known risks.
Each data card should list split policy.
Each data card should list license concerns if known.

## V3 Specific Model Cards To Write
Write a model card for V0.
Write a model card for V1 frozen probe.
Write a model card for V1.5 LoRA.
Write a model card for V2 two-expert.
Each model card should list architecture.
Each model card should list training data manifest.
Each model card should list training config.
Each model card should list validation metrics.
Each model card should list GASBench metrics.
Each model card should list calibration method.
Each model card should list package hash.
Each model card should list push status.

## V3 Risk Register
Risk: LoRA research may not transfer perfectly from localization to SN34 binary classification.
Mitigation: compare frozen probe, LoRA, and partial fine-tune on same validation.
Risk: DINOv3 implementation may not package cleanly in GASBench sandbox.
Mitigation: test packaging before long training.
Risk: two-expert model may be too slow.
Mitigation: benchmark V2 debug before full.
Risk: high resolution may exceed memory.
Mitigation: use 384 before 448 or 512.
Risk: Brier improves while MCC drops.
Mitigation: select by SN34, not Brier alone.
Risk: public benchmark overfit.
Mitigation: keep internal holdouts and GAS recent split.
Risk: private holdout mismatch.
Mitigation: maximize generator and domain diversity.
Risk: stale docs cause wrong netuid.
Mitigation: verify current netuid before registration.

## V3 References To Keep In Mind
BitMind GAS architecture blog: `https://bitmind.ai/blog/gas-subnet-34-generative-adversarial-engine`.
BitMind GAS introduction blog: `https://bitmind.ai/blog/introducing-bitmind-gas`.
GAS-Station Hugging Face org: `https://huggingface.co/gasstation`.
GASBench Safetensors spec: `gasbench/docs/Safetensors.md`.
BitMind discriminator guide: `bitmind-subnet/docs/Discriminative-Mining.md`.
DINOv3 LoRA image forensics paper: arXiv `2604.16083`.
Cross-generator DINOv3 paper: arXiv `2511.22471`.
HEDGE paper: arXiv `2604.03555`.
NTIRE 2026 robust AI-generated image detection report: arXiv `2604.11487`.
Use these as design input.
Do not treat non-SN34 challenge scores as guaranteed SN34 scores.

## V4 Upgrade Note
This V4 section incorporates the changed files `docs/whatismiss.md`, `docs/whatismissing_1.md`, `docs/whatmiss_2.md`, and `docs/whatmiss_3.md`.
It also incorporates a fresh 2026 web check for NTIRE 2026, HEDGE, DINOv3+LoRA, DINOv3 Hugging Face model cards, GAS-Station, FakeClue, and BitMind GAS.
The purpose of V4 is to turn the plan from a strong strategic document into a precise production blueprint.
The V4 principle is simple: current local BitMind/GASBench code defines what can be submitted; 2026 research defines what should be explored; claims that conflict with local code are documented as legacy or verify-before-use.
The plan must not blindly import every idea from research.
The plan must rank ideas by impact, cost, and SN34 compatibility.
The plan must preserve the image-first execution path.
The plan must add missing high-severity operational controls before training.

## V4 Confirmed Current Mechanics
Current local `bitmind-subnet` version is the source for CLI behavior.
Current local `gasbench` version is the source for benchmark behavior.
Current discriminator push CLI accepts `--image-model`, `--video-model`, and `--audio-model`.
Current discriminator push CLI expects ZIP files.
Current GASBench competition path requires Safetensors model directories.
Current GASBench CLI rejects `.onnx` inputs for competition.
Legacy ONNX utilities still exist in the repo.
Legacy ONNX docs still exist in the repo.
Legacy ONNX references should not drive the current build.
The plan must include a Day-0 CLI format verification because upstream can change.
The plan must run `gascli d push --help` before packaging.
The plan must run `gasbench run --help` before benchmark automation.
The plan must record the exact CLI output in an environment report.

## V4 Day-0 Verification Procedure
Before any model training, run this verification sequence.
Run `cd /home/sina/projects/BitMind_discriminator/bitmind-subnet`.
Run `source .venv/bin/activate`.
Run `gascli d push --help`.
Run `gascli d benchmark --help`.
Run `gascli d perf --help`.
Run `cd /home/sina/projects/BitMind_discriminator/gasbench`.
Run `gasbench run --help`.
Run `sed -n '1,140p' gasbench/docs/Safetensors.md`.
Run `sed -n '568,610p' bitmind-subnet/gas/cli.py`.
Record whether `--image-model` expects a ZIP or directory.
Record whether `gasbench run` accepts directories only.
Record whether `.onnx` is rejected.
Record allowed imports from `gasbench/docs/Safetensors.md`.
Record current `bitmind-subnet/VERSION`.
Record current `gasbench/pyproject.toml` version.
If CLI output disagrees with this plan, update this plan before training.

## V4 Active Format Decision
Use Safetensors for all new competition submissions.
Use a directory for local `gasbench run`.
Use a ZIP for `gascli d push`.
The local model directory must contain `model_config.yaml`.
The local model directory must contain `model.py`.
The local model directory must contain `*.safetensors`.
The pushed ZIP must contain these same files.
Do not use ONNX unless BitMind current CLI explicitly reintroduces it.
If DeepWiki or old docs mention `--onnx-dir`, mark them legacy.
If a future CLI adds `--model-zip`, verify exact meaning before changing scripts.

## V4 Confirmed Allowed Imports
Allowed PyTorch imports include `torch`, `torch.nn`, `torch.nn.functional`, `torch.cuda.amp`, `torchvision`, `torchvision.models`, `torchvision.transforms`, and `torchaudio`.
Allowed ML framework imports include `transformers`, `timm`, `einops`, `safetensors`, `safetensors.torch`, and `flash_attn`.
Allowed image/video imports include `PIL`, `PIL.Image`, `cv2`, `skimage`, and `decord`.
Allowed scientific imports include `numpy`, `scipy`, `scipy.ndimage`, and `scipy.signal`.
Allowed vision utility imports include `fvcore` and `ultralytics`.
Allowed standard-library imports include `math`, `functools`, `typing`, `collections`, `dataclasses`, `enum`, `abc`, and `pathlib`.
Blocked system imports include `os`, `sys`, `subprocess`, and `shutil`.
Blocked network imports include `socket`, `requests`, `urllib`, `http`, `asyncio`, `aiohttp`, `httpx`, `ftplib`, `smtplib`, and `telnetlib`.
Blocked serialization imports include `pickle`, `marshal`, `shelve`, `dill`, `cloudpickle`, and `joblib`.
Blocked code-execution calls include `eval`, `exec`, `compile`, `__import__`, `getattr`, `setattr`, `globals`, and `locals`.
The production `model.py` must stay inside this allowlist.
Training code may use broader libraries.
Packaging code must statically check `model.py` before zipping.

## V4 Sandbox Import Validator
Create `src/sn34disc/packaging/validate_imports.py`.
The script must parse `model.py` with Python AST.
The script must list every `import` and `from ... import ...`.
The script must compare imports against the confirmed allowed list.
The script must reject blocked imports.
The script must scan for blocked function calls.
The script must reject `eval`.
The script must reject `exec`.
The script must reject `compile`.
The script must reject `__import__`.
The script must reject `getattr`.
The script must reject `setattr`.
The script must reject `globals`.
The script must reject `locals`.
The script must run inside `scripts/preflight_image.sh`.
No package can be zipped if import validation fails.

## V4 Model ID Specification
Use `facebook/dinov3-vitl16-pretrain-lvd1689m` as the realistic first serious DINOv3 ViT-L model.
Use `facebook/dinov3-vitb16-pretrain-lvd1689m` as a cheaper baseline if hardware is limited.
Use `facebook/dinov3-vith16plus-pretrain-lvd1689m` as a later high-end route if hardware allows.
Use `facebook/dinov3-vit7b16-pretrain-lvd1689m` only as a rented-cluster experiment.
DINOv3 ViT models use patch size 16.
Input heights and widths should be multiples of 16.
The initial practical resolution is 288.
The high-resolution expert should test 384 first.
The high-resolution expert should test 448 second.
The high-resolution expert should only test 512 if runtime permits.
Do not assume ImageNet normalization without checking the model processor.
Extract normalization from `AutoImageProcessor.from_pretrained(model_id)` during training setup.
Copy the resolved normalization constants into `model_config.yaml` and `model.py`.
Do not let `model.py` download the processor at inference.

## V4 Library Version Requirements
Training environment should use PyTorch 2.7.1 or newer for DINOv3 compatibility.
Training environment should use `transformers` 4.56.0 or newer for native DINOv3 support.
Training environment should use `timm` 1.0.20 or newer if using timm DINOv3 variants.
Training environment should use `safetensors` 0.4.0 or newer.
Training environment should use `albumentations` 1.4.0 or newer for CPU augmentation.
Training environment should use `kornia` for GPU augmentation.
Training environment should use `imagehash` for pHash/dHash/aHash.
Training environment may use `mlflow` or W&B, but submitted `model.py` must not import them.
Training environment may use `peft`, but submitted `model.py` should not depend on unmerged PEFT adapters unless verified by GASBench.

## V4 DINOv3 Normalization Verification
Create `src/sn34disc/models/inspect_backbone_config.py`.
The script must load `AutoImageProcessor.from_pretrained(model_id)`.
The script must print image mean.
The script must print image std.
The script must print expected resize and crop settings if available.
The script must print patch size if available.
The script must print hidden size.
The script must print number of register tokens if available.
The script must write `artifacts/reports/backbone_config_<model>.json`.
Training and packaging must use the same mean/std.
If model processor is unavailable in package, hard-code the resolved constants in `model.py`.
Do not use ImageNet stats blindly.

## V4 Reference Implementation Policy
Do not blindly clone DINOv3-IML as the base project.
DINOv3-IML is useful for LoRA image-forensics ideas.
DINOv3-IML is localization-oriented, not directly SN34 binary classification.
Use Hugging Face `transformers` as the primary DINOv3 implementation path.
Study DINOv3-IML for LoRA configuration and forensic training patterns.
Study `ceofast/dinov3-quantized-finetuning` for Hugging Face DINOv3 classification patterns if available.
Study `RobvanGastel/dinov3-finetune` for clean LoRA adaptation patterns if available.
Study `rustyneuron01/AI-Generated-Content-Detection` as a reference for SN34-like packaging and calibration if available.
Do not import third-party repo code into submitted `model.py` without checking licenses and sandbox compatibility.
Record every reference repo commit hash if cloned.

## V4 Model Roadmap
V0 is a tiny CNN package validation model.
V1 is a frozen DINOv3 linear or MLP probe.
V1.5 is DINOv3 ViT-L LoRA plus Brier-aware loss and temperature/bias calibration.
V1.6 is V1.5 with token-ranked patch pooling.
V1.7 is V1.6 with 36-family distortion robustness.
V2 is two DINOv3 experts with logit fusion.
V2.5 is V2 with GLASS-style global-local crop route.
V3 is HEDGE-style: staged DINOv3 route, high-resolution route, and MetaCLIP2 route.
V3.5 is V3 with dual-gating fusion.
V4 research track explores Effort-style orthogonal features and knowledge retention.
V5 research track distills the ensemble into a smaller runtime-efficient student.

## V4 Frozen Probe Is Not Just A Toy
Frozen DINOv3 features can be competitive for cross-generator generalization.
The frozen probe should be treated as a real baseline.
The frozen probe should use CLS token, register tokens, patch-average token, and token-ranked patch pooling variants.
The frozen probe should be benchmarked with the same validation splits as LoRA.
If frozen probe is strong and LoRA overfits, use frozen probe as the deployed V1.
Do not assume LoRA always wins SN34.
Use same data, same validation, and same calibration when comparing frozen probe vs LoRA.

## V4 Token-Ranking Module
Create `src/sn34disc/models/token_ranker.py`.
The module should accept DINOv3 hidden states.
The module should separate CLS token.
The module should separate register tokens if present.
The module should separate patch tokens.
The module should compute a token score.
First token score option is patch-token L2 norm.
Second token score option is cosine distance from mean patch token.
Third token score option is learned attention score.
Keep top-K percent patch tokens.
Start with top 50 percent.
Average the selected patch tokens.
Concatenate selected-patch average with CLS and register summary.
Feed concatenated representation into binary head.
Compare token-ranked pooling against CLS-only.
Compare token-ranked pooling against CLS plus mean patch pooling.
Add acceptance gate: token-ranking must improve validation SN34 or be disabled.

## V4 Multi-Aspect Classification Head
Implement a MAC-style classification head for DINOv3 ViT.
Use CLS token.
Use register token summary.
Use average patch token.
Use token-ranked patch summary.
Concatenate these vectors.
Pass through MLP head.
Use dropout only during training.
Output `[B, 2]` logits.
This head is a low-cost way to exploit DINOv3 patch structure.
This should be tested before more expensive V3 architecture work.

## V4 Brier-Aware Loss Implementation
Create `src/sn34disc/training/losses.py`.
Implement `brier_aware_loss(logits, targets, lambda_brier=0.5)`.
Compute cross entropy.
Compute softmax probability for class 1.
Compute Brier as mean squared error against binary targets.
Return `ce + lambda_brier * brier`.
Implement optional focal cross entropy.
Implement `focal_brier_loss`.
Start with `lambda_brier=0.25`.
Test `lambda_brier=0.5`.
Do not exceed `lambda_brier=1.0` until validated.
Checkpoint by validation SN34.
Log CE, Brier loss, MCC, Brier metric, and SN34 separately.

## V4 LogitCalibrator
Create `src/sn34disc/models/calibrator.py`.
Implement a post-hoc calibrator with trainable temperature.
Implement optional trainable 2-class bias.
Use `calibrated_logits = logits / temperature + bias`.
Constrain temperature positive with softplus or clamp.
Fit calibrator on held-out calibration split.
Use NLL as primary calibration objective.
Report Brier before calibration.
Report Brier after calibration.
Report SN34 before calibration.
Report SN34 after calibration.
Freeze backbone and classifier during calibration.
Save calibrator parameters into final safetensors.
Include calibrator inside `model.py`.

## V4 LoRA Export Verification
The training code may use PEFT or custom LoRA.
The submitted package should prefer merged weights.
Create `scripts/verify_lora_merge.sh`.
The script must load base model plus LoRA adapter in training environment.
The script must merge adapter into model weights if supported.
The script must export merged state dict to safetensors.
The script must render package `model.py` without importing `peft`.
The script must run `validate_imports.py`.
The script must run `gasbench --debug`.
The script must compare logits from unmerged training model and merged package on 32 fixed samples.
The max absolute logit difference should be below a defined tolerance.
If merge verification fails, do not continue training that branch.

## V4 Distortion Curriculum V2
Use four distortion levels.
Use five degradation families.
Family 1 is JPEG and recompression.
Family 2 is blur.
Family 3 is resize and crop.
Family 4 is noise.
Family 5 is recapture and display artifacts.
Level 0 is clean.
Level 1 uses one mild transformation.
Level 2 uses one to three mild or moderate transformations.
Level 3 uses three to six moderate transformations.
Level 4 uses fixed heavy transformations.
Maintain clean validation.
Maintain distorted validation.
Compute transformation robustness gap.
Transformation robustness gap is clean accuracy minus worst-distortion accuracy.
Do not push if transformation robustness gap is large.
Use Kornia for GPU-friendly Levels 0 to 2.
Use Albumentations for complex CPU Levels 3 to 4.

## V4 Distortion Parameter Defaults
JPEG mild quality range is 75 to 95.
JPEG moderate quality range is 45 to 85.
JPEG heavy quality range is 25 to 60.
Gaussian blur mild sigma range is 0.2 to 0.8.
Gaussian blur moderate sigma range is 0.8 to 1.8.
Gaussian blur heavy sigma range is 1.8 to 3.0.
Gaussian noise mild sigma range is 2 to 8.
Gaussian noise moderate sigma range is 8 to 20.
Gaussian noise heavy sigma range is 20 to 35.
Downscale mild scale range is 0.75 to 1.0.
Downscale moderate scale range is 0.45 to 0.85.
Downscale heavy scale range is 0.25 to 0.60.
Crop mild area range is 0.85 to 1.0.
Crop moderate area range is 0.60 to 0.95.
Crop heavy area range is 0.35 to 0.80.
Always validate that distortions remain realistic.

## V4 GLASS Global-Local Expert
Create `src/sn34disc/models/glass_attention.py`.
GLASS route should process one global resized image.
GLASS route should process multiple local crops.
Local crops should use spatially stratified sampling.
Start with a 3 by 3 grid.
Sample one crop per grid cell during training.
Use deterministic crop selection during inference if needed.
Use 4 local crops at first for runtime.
Use 9 local crops only if runtime allows.
Encode global view with DINOv3 or ConvNeXt DINOv3.
Encode local crops with a faster expert if possible.
Aggregate local logits with attention weights.
Fuse global and local logits in logit space.
Use this as Expert B upgrade, not V1.

## V4 Locate-Then-Examine Route
Create `src/sn34disc/models/locate_then_examine.py`.
Stage 1 processes global 288 image.
Stage 1 outputs logits and patch suspiciousness scores.
Patch suspiciousness can come from token ranker or attention.
Select top suspicious regions.
Crop original image around selected regions.
Stage 2 processes selected crops at higher resolution.
Stage 2 outputs local logits.
Fuse global logits and local logits.
Use this in V3 after V2 is stable.
Do not block first submission on this module.
Benchmark runtime carefully.

## V4 Dual-Gating Fusion
Create `src/sn34disc/models/dual_gating.py`.
Input is logits from N experts.
First compute mean logits.
Compute each branch deviation from mean.
Outlier gate downweights branches with large deviation.
Second gate detects majority-dominated low-margin cases.
Second gate can use validation-trained correction weights.
Keep gates lightweight.
No network calls.
No dynamic imports.
No expensive control flow.
Gating must improve validation SN34.
If gating hurts calibration, disable it.

## V4 MetaCLIP2 Branch
Use MetaCLIP2, not generic CLIP, for the heterogeneity route where available.
Research notes identify `facebook/metaclip2-vitl14` as the target.
Verify exact Hugging Face model ID before implementation.
If MetaCLIP2 is unavailable or gated, use CLIP ViT-L/14 as fallback.
The MetaCLIP2 branch should be Route C in V3.
Route C should train as frozen features plus linear probe first.
Route C should not block V1 or V2.
Route C is useful because its errors should decorrelate from DINOv3.

## V4 ConvNeXt DINOv3 Expert
Add ConvNeXt DINOv3 as an efficiency route.
DINOv3 model cards list ConvNeXt T/S/B/L variants distilled from ViT-7B.
ConvNeXt route is useful for local crops and video frames.
ConvNeXt route should be benchmarked against ViT-L for runtime and SN34.
ConvNeXt route may be used as Expert B local-crop encoder.
ConvNeXt route may be used as distilled student baseline.
Do not assume 30x speedup on your hardware without measuring.

## V4 Knowledge Retention
Create `src/sn34disc/training/knowledge_retention.py`.
Track a small upstream image classification probe if feasible.
Use a frozen DINOv3 teacher for feature retention.
Add feature MSE or cosine retention loss between frozen teacher features and adapted model features.
Use retention loss only on real broad-domain images at first.
Start with small coefficient.
Report whether retention improves holdout generalization.
If retention hurts SN34, disable it.
The goal is preventing catastrophic forgetting during weekly adaptation.

## V4 Orthogonal Feature Track
Create `src/sn34disc/models/effort_orthogonal.py` as research track.
Use SVD or PCA on frozen DINOv3 features.
Separate principal semantic subspace from residual subspace.
Freeze semantic subspace.
Train classifier on residual forgery-sensitive features.
Compare against LoRA on leave-one-generator-out validation.
Do not put this in first submission.
Use it as an alternative if LoRA overfits.

## V4 Continual Learning Weekly Refresh
Create `src/sn34disc/training/continual_learner.py`.
Maintain replay buffer from previous weeks.
Replay buffer should be 5 to 10 percent of weekly training data.
Replay buffer must include old GAS-Station generator families.
Replay buffer must include real data.
Replay buffer must include semisynthetic hard cases.
Use EWC or feature-retention loss if weekly fine-tune forgets old data.
Track old-week validation and new-week validation separately.
Do not push a model that improves new-week data but regresses old-week data badly.

## V4 GAS-Station Freshness Delta Procedure
Use `week_partition` from `gasstation/gs-images-v3` when available.
Use `timestamp` and `upload_timestamp` when available.
Store latest ingested `week_partition` in data registry.
Weekly refresh should query new rows only.
Weekly refresh should not redownload all historical data.
Weekly refresh should produce `manifest_gasstation_delta_<week>.parquet`.
Weekly refresh should compute per-generator counts.
Weekly refresh should compute per-validator counts.
Weekly refresh should compute model-name counts.
Weekly refresh should add delta samples to training candidate pool.
Weekly refresh should preserve previous weeks in replay buffer.

## V4 Drift Monitor
Create `src/sn34disc/monitoring/drift_monitor.py`.
Track validation score by GAS-Station week.
Track validation score by generator hotkey.
Track validation score by generator model.
Track false-negative rate by generator model.
Flag a generator family if accuracy drops more than 5 percentage points.
Flag GAS-Station week if SN34 drops more than 0.03 versus previous week.
Trigger targeted retraining when drift threshold is exceeded.
Write drift report to `artifacts/reports/drift_<date>.md`.

## V4 Semisynthetic Gates
Semisynthetic examples are labeled synthetic for binary scoring.
Semisynthetic must still have separate recall gates.
Create `val_semisynthetic_faceswap`.
Create `val_semisynthetic_inpainting`.
Create `val_semisynthetic_document`.
Create `val_semisynthetic_video_later`.
Do not push if semisynthetic recall drops below the selected threshold.
Initial semisynthetic recall threshold should be set after baseline.
Target semisynthetic recall should improve every week until stable.
Oversample semisynthetic hard negatives if recall lags.
Track semisynthetic Brier separately.

## V4 Human Vertical Strategy
Human vertical is a separate image/video opportunity.
Do not ignore it after first general image success.
Week 1 stays general image.
Week 2 may start human-image data manifest if general image pipeline is stable.
Human image model should emphasize faces, people, body, and manipulated human content.
Use `image_human_datasets.yaml`.
Human video model should use `video_human_datasets.yaml`.
Do not push audio with human vertical.
Track human vertical separately in model registry.
Do not let human vertical distract from general image until first general model is working.

## V4 Competitor Monitoring
Create `src/sn34disc/monitoring/competitor_monitor.py`.
Use public leaderboard if available.
Use `gascli d perf` for own scores.
Use Bittensor metagraph for UID registration and emissions context.
Record top visible scores if API allows.
Record your rank if available.
Record score gap to top model if available.
Record modality and vertical.
Record timestamp.
Use competitor data to decide whether a small improvement is worth pushing.
Do not scrape aggressively.
Respect API terms.

## V4 WTA Timing Strategy
Create `src/sn34disc/monitoring/threshold_tracker.py`.
Winner-take-all behavior means submission timing can matter.
If a decaying threshold is visible, estimate current threshold.
If threshold is not visible, use leaderboard score history as proxy.
Avoid pushing marginal improvements immediately after a new leader spike.
Prefer pushing when improvement is substantial or threshold appears decayed.
Never delay a clearly superior model too long.
Document every push timing decision.

## V4 Rollback Procedure
A bad push must have a recovery path.
Always keep the previous deployed ZIP.
Always keep the previous package hash.
Always keep the previous model registry row.
If new push performs worse, re-push the previous ZIP if the server allows replacement.
If server supports multiple submissions per modality, identify active/confirmed submission behavior before relying on rollback.
Record whether `submissions_max` from upload API is greater than one.
Record `submissions_used` after every push.
If rollback is impossible, stop pushing until the next candidate is clearly better.
Add rollback command to runbook but require manual confirmation.

## V4 Submission Slots
README says one model per modality per hotkey.
Discriminative mining docs mention up to three models per modality per hotkey.
Upload API returns `submissions_used` and `submissions_max`.
This is a current ambiguity.
Resolve it empirically via push response or official Discord before designing strategy around multiple slots.
Default safe assumption: one active production model per modality/vertical.
If multiple slots are confirmed, use slots for candidate, champion, and rollback.
Do not assume multiple slots until confirmed.

## V4 Hardware And Rental Strategy
Local training target depends on available GPU memory.
If GPU has less than 24 GB, start with frozen DINOv3-B or ConvNeXt route.
If GPU has 24 GB, train ViT-L LoRA at 224 or 288 with gradient accumulation.
If GPU has 48 GB, train ViT-L LoRA at 288 and test 384.
If GPU has 80 GB, train high-resolution expert and larger batches.
Use rented A100 80GB for high-resolution Expert B.
Use rented H100 only if cost is justified by model improvement.
Use spot rental only for restartable training.
Use on-demand rental for long non-restartable runs.
Record GPU hours per experiment.
Record cost per experiment.
Stop experiments that do not beat baseline after early validation.

## V4 GPU Health Monitoring
Create `src/sn34disc/monitoring/gpu_health.py`.
Poll `nvidia-smi` every 60 seconds during training.
Log GPU memory used.
Log GPU utilization.
Log GPU temperature.
Log power draw.
Log training step.
Log examples per second.
Abort or alert on overheating.
Write GPU logs to `artifacts/reports/gpu_<run_id>.csv`.
This prevents silent failed long runs.

## V4 Experiment Tracking
Use local JSONL registry by default.
Optionally use MLflow in training environment.
Do not import MLflow in submitted model.
Use three experiment phases.
Screening phase uses cheap small runs.
Candidate phase uses larger validation and calibration.
Submission phase uses GASBench debug, small, full, and package hash.
Only submission phase models can be pushed.
Every experiment must have a run ID.
Every experiment must link to data manifest.
Every experiment must link to code commit if available.

## V4 Generator Leave-One-Out Validation
Create `src/sn34disc/benchmark/leave_one_generator_out.py`.
Group synthetic samples by generator family or model name.
Train or validate with one generator family held out.
Report score on held-out generator.
Repeat for major generator families.
Use this as a private-holdout proxy.
Do not trust random split alone.
Add no-push warning if leave-one-generator-out fails badly.

## V4 Transformation Robustness Metric
Create `src/sn34disc/benchmark/transformation_gap.py`.
Evaluate clean validation set.
Evaluate Level 1 transformed validation set.
Evaluate Level 2 transformed validation set.
Evaluate Level 3 transformed validation set.
Evaluate Level 4 transformed validation set.
Compute accuracy gap.
Compute MCC gap.
Compute Brier gap.
Compute SN34 gap.
Report worst-case gap.
Use this to tune distortions.

## V4 QuAD-Style Near-Duplicate Stability
Near-duplicate images can produce inconsistent predictions.
Use perceptual hashes to identify near-duplicate groups.
Evaluate prediction variance within near-duplicate groups.
Flag groups where predictions flip.
Use quality-weighted calibration as research track.
Add unstable near-duplicates to hard-negative mining.
Do not let near-duplicate leakage inflate validation.

## V4 TADA-Style Targeted Data Selection
Do not add synthetic data blindly forever.
Use failure analysis to identify missing generator types.
Use failure analysis to identify missing domains.
Use failure analysis to identify missing distortions.
Select new synthetic datasets or GAS slices that match failures.
Prioritize targeted data over random bulk after V1.5.
Create `src/sn34disc/data/targeted_augmentation.py`.
Self-generation remains optional and low priority because GAS-Station provides fresh adversarial data.

## V4 Self-Generated Data Policy
Do not build self-generation pipeline in month 1.
GAS-Station and Hugging Face datasets are enough for first serious submissions.
Self-generation may be useful later for targeted failure modes.
If used, self-generation must be logged with prompts and generator versions.
If used, self-generation must not contaminate validation.
If used, self-generation should focus on failure modes, not random volume.
Do not spend API budget before public data pipeline is strong.

## V4 FakeClue And Bananamark Additions
Add `bitmind/FakeClue` to Tier 1 synthetic and real-source analysis.
FakeClue contains over 100k images and artifact explanation annotations.
Use FakeClue categories: chameleon, doc, ff++, genimage, satellite.
Use FakeClue for document, satellite, and face-manipulation robustness.
Add `Rapidata/bananamark-dataset` to semisynthetic or synthetic hard-case tier.
Use FakeClue annotation text only in training analysis, not submitted `model.py`.
Track FakeClue category in manifest.

## V4 NTIRE Dataset Addition
Add `deepfakesMSU/NTIRE-RobustAIGenDetection-val` as optional evaluation data.
Search for public train split availability before training with it.
Treat NTIRE validation as external benchmark when possible.
NTIRE 2026 data has 108,750 real and 185,750 AI-generated images from 42 generators in the challenge report.
NTIRE 2026 includes 36 transformations.
Use NTIRE to stress robust detection.
Do not overfit NTIRE if using it for external validation.

## V4 C2PA Provenance Policy
Create `src/sn34disc/data/provenance_extractor.py`.
Extract C2PA metadata when available in training data.
Store provenance fields in manifest.
Use provenance only for data analysis and weak labels.
Do not rely on provenance metadata being available at inference.
Do not design a detector that fails when metadata is stripped.
Use visual model as primary signal.
Use provenance to stratify validation and understand generator source.

## V4 Adversarial Evasion Testing
Create `src/sn34disc/benchmark/anti_forensic_tests.py`.
Test JPEG recompression.
Test blur.
Test resize.
Test crop.
Test noise.
Test screenshot/recapture simulation if possible.
Test small adversarial perturbation only in offline research.
Do not train unsafe evasion code into production without need.
Use evasion tests to measure robustness, not to exploit validators.

## V4 Video V2 And V3 Expansion
Video V1 is frame encoder plus mean or attention pooling.
Video V2 adds temporal transformer over frame features.
Video V3 adds motion consistency features.
Video V3 should consider optical flow or frame-difference features.
Video V3 should track temporal flicker artifacts.
Video V3 should track identity consistency for face video.
Video semisynthetic data needs separate recall gates.
Use ConvNeXt DINOv3 or smaller ViT for runtime.
Do not use Molmo or Qwen as submitted video detector first.
Use VLMs only for offline analysis or data mining.

## V4 Knowledge Distillation Path
Create `src/sn34disc/training/knowledge_distillation.py`.
Teacher is V2 or V3 ensemble.
Student is efficient ConvNeXt, MobileNet, ShuffleNet, or small ViT.
Distill logits with temperature.
Distill intermediate features if architecture allows.
Train student on hard examples and broad data.
Benchmark student runtime.
If multiple submission slots are confirmed, student may be candidate slot.
If only one slot is active, student must beat ensemble on SN34/runtime tradeoff to deploy.

## V4 Evolutionary Fusion
Create `src/sn34disc/training/evolutionary_fusion.py`.
Use simple grid search first.
Use Bayesian or NSGA-II optimization later.
Optimize validation SN34.
Include inference time penalty.
Include Brier penalty.
Include semisynthetic recall constraint.
Do not overfit fusion weights to one validation split.
Use cross-validation across generator groups.

## V4 Progressive Resizing
Add progressive resizing option to training configs.
Start at 224 for early epochs.
Move to 288 for main training.
Move to 384 for high-resolution fine-tune.
Use 448 only for Expert B or V3.
Do not change resolution without recalibrating.
Do not compare checkpoints at different resolutions without noting it.

## V4 Packed Ensemble Research Track
Create `src/sn34disc/models/packed_ensemble.py` as optional research.
Use subnetworks or stochastic heads for calibration.
Compare against temperature scaling.
Compare against two-expert ensemble.
Disable if runtime increases too much.
Use only after V2 is stable.

## V4 RL Metric Optimizer
Create `src/sn34disc/training/rl_metric_optimizer.py` as advanced research.
Use only after supervised pipeline is strong.
The SN34 metric is not directly differentiable through MCC.
Policy-gradient or black-box optimization may be unstable.
Start with threshold/fusion-weight optimization, not full model RL.
Use it for calibrator/fusion tuning first.
Do not let RL replace robust supervised training.

## V4 Human-Readable Runbooks
Create `docs/runbooks/day0_verification.md`.
Create `docs/runbooks/package_preflight.md`.
Create `docs/runbooks/push_mainnet.md`.
Create `docs/runbooks/rollback.md`.
Create `docs/runbooks/weekly_refresh.md`.
Create `docs/runbooks/gpu_rental.md`.
Create `docs/runbooks/error_analysis.md`.
Runbooks should contain commands, expected outputs, and failure handling.

## V4 Updated File Additions
Add `src/sn34disc/models/token_ranker.py`.
Add `src/sn34disc/models/calibrator.py`.
Add `src/sn34disc/models/glass_attention.py`.
Add `src/sn34disc/models/locate_then_examine.py`.
Add `src/sn34disc/models/dual_gating.py`.
Add `src/sn34disc/models/packed_ensemble.py`.
Add `src/sn34disc/models/effort_orthogonal.py`.
Add `src/sn34disc/models/inspect_backbone_config.py`.
Add `src/sn34disc/training/losses.py`.
Add `src/sn34disc/training/continual_learner.py`.
Add `src/sn34disc/training/knowledge_retention.py`.
Add `src/sn34disc/training/knowledge_distillation.py`.
Add `src/sn34disc/training/evolutionary_fusion.py`.
Add `src/sn34disc/training/rl_metric_optimizer.py`.
Add `src/sn34disc/data/provenance_extractor.py`.
Add `src/sn34disc/data/targeted_augmentation.py`.
Add `src/sn34disc/data/evoaug_pipeline.py`.
Add `src/sn34disc/benchmark/leave_one_generator_out.py`.
Add `src/sn34disc/benchmark/transformation_gap.py`.
Add `src/sn34disc/benchmark/anti_forensic_tests.py`.
Add `src/sn34disc/packaging/validate_imports.py`.
Add `src/sn34disc/monitoring/drift_monitor.py`.
Add `src/sn34disc/monitoring/threshold_tracker.py`.
Add `src/sn34disc/monitoring/competitor_monitor.py`.
Add `src/sn34disc/monitoring/gpu_health.py`.

## V4 Updated Priority Stack
Critical before serious training: Day-0 CLI verification.
Critical before serious training: V0 package and debug run.
Critical before serious training: import validator.
Critical before serious training: DINOv3 processor normalization extraction.
Critical before serious training: local SN34 metric implementation.
Critical before serious training: Brier-aware loss and calibrator.
High priority week 1: frozen DINOv3 probe.
High priority week 1: LoRA export verification.
High priority week 1: 4-level/5-family distortion curriculum.
High priority week 1: FakeClue and Bananamark in manifest.
High priority week 2: token-ranking.
High priority week 2: semisynthetic recall gates.
High priority week 2: drift monitor.
High priority week 2: leave-one-generator-out validation.
High priority week 3: two-expert fusion.
High priority week 3: GLASS route.
High priority week 4: human vertical evaluation.
Advanced month 2: HEDGE MetaCLIP2 route.
Advanced month 2: dual-gating fusion.
Advanced month 2: continual learning EWC.
Advanced month 2: distillation.
Research only: RL metric optimizer.
Research only: Effort orthogonal decomposition.
Research only: EvoAug.

## V4 Updated Week 1 Plan
Day 0: verify current CLI, Safetensors path, allowed imports, versions, and netuid.
Day 1: build V0 package and run GASBench debug.
Day 2: build manifests with GAS-Station, core real, core synthetic, FakeClue, face-swap, and Bananamark.
Day 3: implement metrics, Brier-aware loss, and calibrator.
Day 4: train frozen DINOv3 probe using Hugging Face DINOv3.
Day 5: implement LoRA training and LoRA merge verification.
Day 6: implement 4-level distortion curriculum and train V1.5.
Day 7: run GASBench debug and small, parse failures, decide whether to continue or package.

## V4 Updated Week 2 Plan
Day 8: add token-ranking and MAC head.
Day 9: add semisynthetic gates and leave-one-generator-out validation.
Day 10: add drift monitor using GAS-Station week partitions.
Day 11: retrain V1.6 with hard negatives.
Day 12: calibrate and run GASBench small.
Day 13: run GASBench full or targeted full.
Day 14: package, preflight, and push only if gates pass.

## V4 Updated Week 3 Plan
Day 15: train Expert B high-resolution or ConvNeXt local expert.
Day 16: implement GLASS-style local crop route.
Day 17: compare Expert B with Expert A.
Day 18: implement logit fusion.
Day 19: tune fusion weights with validation.
Day 20: calibrate fused model.
Day 21: run full benchmark and decide push.

## V4 Updated Week 4 Plan
Day 22: monitor network score and competitor context.
Day 23: perform delta-only GAS-Station refresh.
Day 24: run drift analysis and targeted data selection.
Day 25: retrain with replay buffer.
Day 26: benchmark new candidate.
Day 27: push only if candidate beats deployed model.
Day 28: start human vertical model if general image is stable.
Day 29: start video baseline if image operations are stable.
Day 30: review cost, ranking, score gap, and next month research track.

## V4 Final Corrected Strategy
Do not clone a localization repo as the project base.
Use Hugging Face DINOv3 for classification.
Do not build self-generation in month 1.
Use GAS-Station and GASBench public data first.
Use Safetensors.
Use binary logits.
Train semisynthetic as synthetic.
Track semisynthetic separately.
Run frozen probe first.
Run LoRA second.
Verify LoRA merge before packaging.
Use Brier-aware loss.
Use post-hoc calibration.
Use token-ranking before expensive architectures.
Use distortion robustness before bigger models.
Use two-expert ensemble after V1.5 is stable.
Use GLASS/Locate-Then-Examine after V2 is stable.
Use HEDGE/MetaCLIP2 after V2.5 is stable.
Use continual learning and drift monitoring for weekly refresh.
Use import validation and preflight scripts before every ZIP.
Use rollback and model registry before mainnet push.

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

## 100. V5 Operational Closure
This section closes the remaining practical gaps.
The earlier plan is the strategy.
This V5 section is the execution contract.
Do not treat the plan as complete until every item in this section has an owner, a script, or a recorded verification result.
The highest-risk failures are not research failures.
The highest-risk failures are package failure, sandbox failure, offline-loading failure, runtime failure, stale data, and wrong submission assumptions.

## 101. V5 Exact Network Evaluation Gates
The entrance exam is server-side `gasbench run --small`.
The entrance exam evaluates a reduced sample of benchmark datasets.
The local approximation is `gasbench run --image-model ./candidate_model --small`.
The local approximation for video is `gasbench run --video-model ./candidate_model --small`.
The local approximation for audio is `gasbench run --audio-model ./candidate_model --small`.
The server entrance exam requires at least `80%` average accuracy across submitted modalities.
The entrance exam wall-clock timeout is `5100` seconds.
The full benchmark wall-clock timeout is `18000` seconds per modality.
The full benchmark includes public datasets.
The full benchmark includes private holdout datasets.
The full benchmark includes refreshed weekly GAS-Station data.
Local full runs do not include private holdouts.
Local full runs are necessary but not sufficient.
No model should be pushed if it cannot complete local `--small` comfortably below `5100` seconds.
No model should be pushed if it cannot complete local `--full` comfortably below `18000` seconds for the target modality.
Use local runtime margin because cloud hardware and queue conditions may differ.
Target at least `25%` runtime margin for the entrance exam.
Target at least `25%` runtime margin for full benchmark.
If a model needs more than `3800` seconds on local small image evaluation, reduce model size or resolution.
If a model needs more than `13500` seconds on local full image evaluation, reduce model size or resolution.
If video runtime is close to the limit, reduce frame count before changing architecture.
If audio runtime is close to the limit, reduce spectrogram resolution or encoder size.

## 102. V5 Exact Entrance Gate Checklist
Before push, record local `--debug` status.
Before push, record local `--small` status.
Before push, record local `--small` runtime.
Before push, record local `--small` accuracy.
Before push, record local `--small` MCC.
Before push, record local `--small` Brier.
Before push, record local `--small` SN34 score.
Before push, record local `--small` per-dataset failures.
Before push, record local `--small` semisynthetic false-negative rate.
Before push, record local `--small` real false-positive rate.
Before push, record local `--small` synthetic false-negative rate.
Do not push if local small accuracy is below `85%`.
The server minimum is `80%`, but the local minimum should be higher.
Do not push if local small Brier is near random.
Do not push if local small score is dominated by one dataset.
Do not push if package load time is unstable.
Do not push if two consecutive local runs differ materially without a known reason.
Do not push if `records.parquet` cannot be parsed.
Do not push if the package hash is missing.

## 103. V5 Exact Full Benchmark Gate Checklist
Run full benchmark after small passes.
Run full benchmark with fixed random seed when possible.
Run full benchmark with cached data.
Run full benchmark with fresh GAS-Station data at least once before final push.
Record full runtime.
Record full MCC.
Record full Brier.
Record full SN34 score.
Record full per-dataset metrics.
Record GAS-Station-only metrics.
Record non-GAS-Station metrics.
Record semisynthetic metrics.
Record distorted validation metrics.
Record high-resolution validation metrics.
Record human/faces validation metrics if targeting human vertical.
Do not push if full score regresses versus current best package.
Do not push if full MCC improves but Brier collapses.
Do not push if full Brier improves but semisynthetic false negatives explode.
Do not push if GAS-Station-only score is poor relative to static-public score.
Do not push if a single large public dataset explains most of the gain.
Do not push if private-holdout risk is obviously high from leave-one-generator-out validation.

## 104. V5 Submission Slot Verification
Current local `bitmind-subnet/docs/Discriminative-Mining.md` says up to three models per modality per hotkey.
Current local push code reads `submissions_used`.
Current local push code reads `submissions_max`.
Treat three submissions per modality as the documented target.
Still verify actual server behavior from the first upload response.
After first successful image upload, record `submissions_used`.
After first successful image upload, record `submissions_max`.
After first successful video upload, record `submissions_used`.
After first successful video upload, record `submissions_max`.
After first successful audio upload, record `submissions_used`.
After first successful audio upload, record `submissions_max`.
Do not rely on rollback-by-extra-slot until `submissions_max > 1` is observed.
If `submissions_max == 1`, every push is effectively a replacement-risk operation.
If `submissions_max == 3`, reserve one slot for stable production.
If `submissions_max == 3`, reserve one slot for candidate.
If `submissions_max == 3`, reserve one slot for emergency rollback or high-risk experiment.
Do not burn all slots with weak variants.
Record server upload response JSON in the artifact registry.
Record model R2 key if returned.
Record file hash if returned.
Record blockchain model metadata ID.

## 105. V5 Offline DINOv3 Packaging Rule
The submitted package must be fully offline.
The submitted package must not download model config.
The submitted package must not download image processor config.
The submitted package must not download weights.
The submitted package must not call a remote Hugging Face model ID from `model.py`.
The submitted package must not depend on local training cache paths.
The submitted package must not depend on environment variables.
The submitted package must not import `huggingface_hub`.
The submitted package may use `transformers` only if construction and loading are offline.
The submitted package may include `config.json` if needed.
The submitted package may include local architecture constants if needed.
The submitted package should hard-code normalization constants after verification.
The submitted package should load all weights from bundled `.safetensors`.
The submitted package should use `safetensors.torch.load_file`.
The submitted package should call `model.load_state_dict(state_dict, strict=True)` unless a documented exception exists.
The submitted package should set eval mode in `load_model`.
The submitted package should not instantiate training-only modules.
The submitted package should not include optimizer state.
The submitted package should not include LoRA adapter files unless the submitted `model.py` explicitly and legally loads them inside the sandbox.
Preferred path is to merge LoRA into base weights before export.
If LoRA is not merged, prove the sandbox can load the adapter with allowed imports.

## 106. V5 Offline Package Test Script
Create `sn34_discriminator/src/sn34disc/packaging/test_offline_package.py`.
The script should take `--model-dir`.
The script should unset `HF_HOME` for the child process or point it to an empty temporary directory.
The script should block network if possible.
The script should import package `model.py`.
The script should call `load_model(weights_path, num_classes=2)`.
The script should create a deterministic uint8 image tensor.
The script should run one forward pass.
The script should assert output shape `[B, 2]`.
The script should assert output dtype is floating point.
The script should assert output contains no NaN.
The script should assert output contains no Inf.
The script should run two forward passes.
The script should assert deterministic logits in eval mode.
The script should run on CPU if possible.
The script should run on GPU if available.
The script should print max memory used when GPU is available.
The script should print load time.
The script should print forward latency.
The script should fail if any remote download is attempted.
The script should fail if any blocked import is present.
The script should fail if output appears to be probabilities instead of logits unless explicitly allowed.

## 107. V5 Training-To-Package Logit Parity
Create `sn34_discriminator/src/sn34disc/packaging/check_logit_parity.py`.
The script should load the training checkpoint model.
The script should load the rendered package model.
The script should feed identical deterministic test tensors.
The script should compare raw logits.
The script should compute max absolute difference.
The script should compute mean absolute difference.
The script should compute class prediction agreement.
The script should fail if max absolute difference exceeds tolerance.
Use tolerance `1e-4` for float32 exports.
Use tolerance `5e-3` for bf16 or fp16 exports.
Record parity report in artifact registry.
No package can be pushed without a parity report.
If LoRA is merged, parity must compare pre-merge training model against merged package model.
If calibration is embedded, parity must compare calibrated logits.
If image normalization differs, parity will fail and must be fixed.

## 108. V5 GAS-Station Freshness Commands
Use GASBench support for latest GAS-Station data.
For image GAS-Station-only benchmark, run `gasbench run --image-model ./candidate_model --gasstation-only --download-latest-gasstation-data`.
For video GAS-Station-only benchmark, run `gasbench run --video-model ./candidate_model --gasstation-only --download-latest-gasstation-data`.
For audio GAS-Station-only benchmark, run `gasbench run --audio-model ./candidate_model --gasstation-only --download-latest-gasstation-data`.
For current-week download only, use `gasbench download --gasstation-only`.
For recent multi-week download, use `gasbench download --gasstation-only --num-weeks 4`.
Use four recent weeks as the default weekly refresh window.
Use one current week for fast smoke checks.
Record the ISO week directories downloaded.
Record sample counts per week.
Record generator metadata coverage per week.
Record whether week data was complete.
Record whether cached data or fresh data was used.
Do not train only on the newest week.
Use newest week for drift detection.
Use last four weeks for robust freshness training.
Use older weeks as replay buffer to avoid forgetting.

## 109. V5 Dataset License And Access Audit
Create `sn34_discriminator/metadata/dataset_audit.csv`.
Each row must include `dataset_id`.
Each row must include `modality`.
Each row must include `source`.
Each row must include `license`.
Each row must include `license_url`.
Each row must include `gated`.
Each row must include `requires_hf_token`.
Each row must include `commercial_use_notes`.
Each row must include `training_allowed`.
Each row must include `redistribution_allowed`.
Each row must include `revision`.
Each row must include `download_date`.
Each row must include `sample_count_available`.
Each row must include `sample_count_used`.
Each row must include `cap_reason`.
Each row must include `risk_level`.
Each row must include `notes`.
No large-scale training run should start before Tier 0 and Tier 1 datasets have audit rows.
If a dataset has unclear license, mark risk level `unknown`.
If a dataset is gated, record access approval date.
If a dataset has restricted use, exclude it from training until reviewed.
If a dataset is used only for evaluation, mark it clearly.
If a dataset is generated by BitMind or GAS-Station, still record its license and revision.
Do not assume Hugging Face availability means training permission.

## 110. V5 Dataset Revision Locking
Use Hugging Face revision hashes where available.
Use `snapshot_download` with explicit revision for archive-style datasets when possible.
Use `datasets.load_dataset` with explicit revision when possible.
Record the exact YAML config commit from local GASBench.
Record the exact `gasbench` repo commit used for dataset inventory.
Record the exact `bitmind-subnet` repo commit used for push behavior.
Record the exact local plan version.
Save dataset manifests as immutable parquet files.
Never overwrite a manifest used in a training run.
Every training run should reference manifest hashes.
Every benchmark run should reference package hash.
Every package should reference checkpoint hash.
Every report should reference all three: manifest hash, checkpoint hash, package hash.

## 111. V5 Wallet And Registration Runbook
Before mainnet push, verify wallet exists.
Before mainnet push, verify hotkey exists.
Before mainnet push, verify hotkey address.
Before mainnet push, verify hotkey is registered on netuid `34`.
Before mainnet push, verify chain endpoint.
Before mainnet push, verify enough balance for required operations.
Before mainnet push, verify the package path.
Before mainnet push, verify the package hash.
Before mainnet push, verify the target vertical.
Before mainnet push, verify no wrong modality is included.
Use `gascli d push --help` as the current command source.
Use `gascli d perf --help` as the current performance query source.
Use `btcli` or Bittensor tooling to inspect wallet and registration.
If hotkey is not registered, stop and register before model push.
If registration requires TAO or burn, calculate cost before proceeding.
If using testnet, verify current testnet netuid before registration.
Do not use stale testnet netuid values from old notes.
Do not push from the wrong wallet.
Do not push from a hotkey that is not intended for SN34.
Do not store coldkey secrets in the project directory.
Do not commit `.env` files with wallet names if they reveal operational secrets.

## 112. V5 Mainnet Push Runbook
Activate BitMind environment.
Run `gascli d push --help`.
Confirm CLI still accepts `--image-model`.
Confirm CLI still accepts `--video-model`.
Confirm CLI still accepts `--audio-model`.
Confirm CLI still accepts `--vertical`.
Confirm CLI still defaults to netuid `34`.
Run local package test.
Run local import validation.
Run local logit parity.
Run local `gasbench run --image-model ./candidate_model --debug`.
Run local `gasbench run --image-model ./candidate_model --small`.
Run local `gasbench run --image-model ./candidate_model --full`.
Run local `gasbench run --image-model ./candidate_model --gasstation-only --download-latest-gasstation-data`.
Review benchmark report.
Review package hash.
Review wallet and hotkey.
Then push with `gascli d push --image-model /path/to/image_detector.zip --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY --netuid 34 --vertical general`.
After push, save terminal output.
After push, save upload response.
After push, save `submissions_used`.
After push, save `submissions_max`.
After push, save blockchain metadata result.
After push, wait for status.
After push, run `gascli d perf --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY --modality image --vertical general`.
Repeat performance query until status is terminal.
Archive all results.

## 113. V5 Package Size Discovery
The local docs do not expose a hard max ZIP size.
Treat max server-side package size as unknown until confirmed.
Record compressed ZIP size for every package.
Record uncompressed directory size for every package.
Record safetensors file size.
Record number of parameters.
Record expected GPU memory.
Record load time.
Record one-batch inference latency.
Attempt upload only after local benchmarks pass.
If upload fails due to size, record exact error.
If upload warns about size, record exact warning.
Ask BitMind Discord or current docs for confirmed limit before investing in very large ensembles.
Do not build around DINOv3-7B until upload and runtime constraints are proven.
Prefer DINOv3-Large for first serious package.
Prefer one-expert package until size and runtime are measured.
Add second expert only after one-expert package has complete size and runtime records.
Use bf16 or fp16 weights only after confirming accuracy and calibration do not degrade badly.
Remove unused weights before zipping.
Remove optimizer state before zipping.
Remove training-only config before zipping.
Remove notebooks before zipping.
Remove dataset cache files before zipping.

## 114. V5 Package Manifest
Every ZIP should have a generated package manifest outside the ZIP.
The package manifest should include package name.
The package manifest should include version.
The package manifest should include modality.
The package manifest should include vertical.
The package manifest should include created timestamp.
The package manifest should include package hash.
The package manifest should include zip size.
The package manifest should include uncompressed size.
The package manifest should include weights hash.
The package manifest should include model_config hash.
The package manifest should include model.py hash.
The package manifest should include checkpoint hash.
The package manifest should include training run ID.
The package manifest should include calibration run ID.
The package manifest should include benchmark run IDs.
The package manifest should include import validation status.
The package manifest should include offline package test status.
The package manifest should include logit parity status.
The package manifest should include GASBench debug status.
The package manifest should include GASBench small status.
The package manifest should include GASBench full status.
The package manifest should include GASBench GAS-Station-only status.
No package should be pushed if the manifest is incomplete.

## 115. V5 Implementation Milestone 0
Create `sn34_discriminator/`.
Create Python package layout.
Create config folders.
Create artifact folders.
Create metadata folders.
Create scripts folder.
Create `pyproject.toml`.
Create a minimal README.
Create `.gitignore` that excludes datasets, checkpoints, packages, caches, and secrets.
Create environment setup notes.
Do not start large training before this scaffold exists.

## 116. V5 Implementation Milestone 1
Build V0 package template.
V0 can be a tiny CNN.
V0 must use `model_config.yaml`.
V0 must use `model.py`.
V0 must use `.safetensors`.
V0 must output `[B, 2]` logits.
V0 must pass import validation.
V0 must pass offline package test.
V0 must pass `gasbench --debug`.
V0 should not be pushed.
V0 exists only to prove the packaging pipeline.

## 117. V5 Implementation Milestone 2
Build data manifest generator.
Read GASBench YAML configs.
Extract dataset IDs.
Extract modality.
Extract real/synthetic/semisynthetic media type.
Create Tier 0 image manifest.
Create Tier 1 image manifest.
Create GAS-Station recent-week manifest.
Create validation manifest.
Create dataset audit stub.
Compute file hashes where feasible.
Compute perceptual hashes for images after download.
Save manifests as parquet.
Save manifest metadata as JSON.

## 118. V5 Implementation Milestone 3
Build metrics module.
Implement MCC.
Implement Brier.
Implement SN34 approximation with `alpha=1.2`.
Implement SN34 approximation with `beta=1.8`.
Implement per-dataset metrics.
Implement per-media-type metrics.
Implement semisynthetic false-negative rate.
Implement real false-positive rate.
Implement synthetic false-negative rate.
Implement calibration curve.
Implement ECE for analysis.
Write unit tests against GASBench metric behavior.
Do not trust training metrics until this module is tested.

## 119. V5 Implementation Milestone 4
Build training loop.
Start with frozen DINOv3 features or frozen DINOv3 head training.
Then add LoRA.
Then add partial fine-tune if needed.
Use deterministic config.
Use class-balanced sampling.
Use dataset-balanced sampling.
Use bf16 where stable.
Use gradient clipping.
Use checkpoint saving.
Use validation after each epoch.
Save best checkpoint by SN34 score.
Save best checkpoint by Brier as secondary.
Record every run in experiment registry.

## 120. V5 Implementation Milestone 5
Build calibration pipeline.
Create held-out calibration split.
Fit temperature.
Fit optional bias.
Report pre-calibration Brier.
Report post-calibration Brier.
Report pre-calibration SN34.
Report post-calibration SN34.
Reject calibration if SN34 worsens.
Reject calibration if it hides class collapse.
Save calibration parameters.
Embed calibration in package.
Verify calibrated package parity.

## 121. V5 Implementation Milestone 6
Build package renderer.
Render `model.py`.
Render `model_config.yaml`.
Export merged weights.
Export calibration parameters.
Copy local config if required.
Validate imports.
Run offline package test.
Run logit parity.
Zip package.
Generate package manifest.
Run GASBench debug.
Run GASBench small.
Run GASBench full when ready.
Archive all outputs.

## 122. V5 Implementation Milestone 7
Build benchmark parser.
Parse GASBench `results.json`.
Parse GASBench `summary.txt` if present.
Parse GASBench `records.parquet`.
Extract overall metrics.
Extract per-dataset metrics.
Extract per-generator metrics when available.
Extract GAS-Station week metrics when available.
Extract runtime.
Extract skipped samples.
Extract errors.
Write `failure_report.csv`.
Write `benchmark_report.md`.
Write model comparison table.
Use parser output for push decision.

## 123. V5 Implementation Milestone 8
Build weekly refresh job.
Download latest GAS-Station data.
Update GAS-Station manifest.
Compute freshness delta.
Update replay buffer.
Run drift monitor.
Select hard examples.
Train candidate.
Calibrate candidate.
Benchmark candidate.
Compare against deployed package.
Produce weekly decision report.
Push only after manual approval.

## 124. V5 Implementation Milestone 9
Build operations registry.
Create `runs/experiments`.
Create `runs/packages`.
Create `runs/benchmarks`.
Create `runs/submissions`.
Create `runs/reports`.
Every experiment gets an ID.
Every package gets an ID.
Every benchmark gets an ID.
Every submission gets an ID.
Every pushed model must link to its package ID.
Every package must link to training and calibration IDs.
Every benchmark must link to package ID.
Every report must link to benchmark IDs.
This prevents confusion after multiple weekly iterations.

## 125. V5 Final Missing-Item Verdict
The strategy is complete enough to begin implementation.
The plan is not complete if it remains only a document.
The immediate next step is not more architecture research.
The immediate next step is to build the V0 package scaffold.
The second step is to build the data manifest and metric modules.
The third step is to train the first DINOv3 baseline.
The fourth step is to package and benchmark.
The fifth step is to push only if the package clears all V5 gates.
Do not add more advanced model branches until V0 packaging and V1 training work.
Do not add video until image packaging, scoring, calibration, and weekly refresh are stable.
Do not add audio until image is economically credible and video has at least a baseline.
The project should now move from planning to implementation.
