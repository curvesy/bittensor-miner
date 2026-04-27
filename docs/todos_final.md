# BitMind SN34 Discriminator Final TODOs

## Purpose
This file is the concrete implementation checklist.
Use it as the build order.
Use `docs/how_todos.md` for implementation details, command shapes, code skeletons, and the direct-DINO path.
Do not skip steps.
Do not start advanced architecture before the package pipeline works.
If skipping the tiny V0 CNN, replace Step 3 with the DINO smoke package described in `docs/how_todos.md`.
Do not skip package proof entirely.

## Step 1: Day-0 Repo And CLI Verification
Read `bitmind-subnet/VERSION`.
Read `gasbench/pyproject.toml`.
Run `gascli d push --help`.
Run `gascli d perf --help`.
Run `gasbench run --help`.
Run `gasbench download --help`.
Read `gasbench/docs/Safetensors.md`.
Read `bitmind-subnet/docs/Discriminative-Mining.md`.
Read `bitmind-subnet/docs/Incentive.md`.
Confirm Safetensors is current.
Confirm ONNX is not accepted.
Confirm `--image-model`, `--video-model`, and `--audio-model`.
Confirm `--vertical general|human`.
Confirm human vertical is image/video only.
Confirm `num_classes: 2`.
Confirm allowed imports.
Confirm entrance exam is `--small`.
Confirm entrance threshold is `80%`.
Confirm entrance timeout is `5100` seconds.
Confirm full timeout is `18000` seconds.
Record DINOv3 license acceptance for `facebook/dinov3-vitb16-pretrain-lvd1689m`.
Record DINOv3 license acceptance for `facebook/dinov3-vitl16-pretrain-lvd1689m`.
Record DINOv3 license acceptance for `facebook/dinov3-vith16plus-pretrain-lvd1689m`.
Record DINOv3 license acceptance for `facebook/dinov3-vit7b16-pretrain-lvd1689m`.
Record DINOv3 license acceptance for DINOv3 ConvNeXt tiny, small, and base checkpoints.
Accept gated DINOv3 terms before any dependent training run.
Fail Day-0 if a planned backbone is gated and unaccepted.
Verify reward-pool scope in `bitmind-subnet/neurons/validator/`.
Record whether image, video, and audio pools are independent.
Record whether `vertical=human` is separate from `vertical=general`.
Grep `gasbench/src/gasbench/` for augmentation constants.
Mirror benchmark augmentation constants if present.
Use plan distortion defaults if benchmark constants are absent.
Write `artifacts/reports/day0_environment.md`.

## Step 2: Create Project Scaffold
Create `sn34_discriminator`.
Create package directories.
Create config directories.
Create artifact directories.
Create metadata directories.
Create run directories.
Create `pyproject.toml`.
Create `README.md`.
Create `.env.example`.
Create `.gitignore`.
Exclude datasets.
Exclude checkpoints.
Exclude package ZIPs if large.
Exclude caches.
Exclude secrets.
Add initial scripts.
Add initial empty registries.
Do not train before scaffold exists.

## Step 3: Build V0 Package Template
Create `packages/image_detector_v0`.
Create `model_config.yaml`.
Create `model.py`.
Create tiny CNN.
Save tiny CNN weights to `model.safetensors`.
Use only allowed imports.
Accept `[B,3,H,W]` uint8.
Normalize internally.
Output `[B,2]` logits.
Define `load_model(weights_path, num_classes=2)`.
Run import validator.
Run offline package test.
Run `gasbench run --image-model packages/image_detector_v0 --debug`.
Fix all package bugs.
Do not push V0.
Keep V0 as package template.

## Step 4: Build Core Package Tools
Create `src/sn34disc/packaging/validate_imports.py`.
Create `src/sn34disc/packaging/test_offline_package.py`.
Create `src/sn34disc/packaging/check_logit_parity.py`.
Create `src/sn34disc/packaging/export_safetensors.py`.
Create `src/sn34disc/packaging/render_model_py.py`.
Create `src/sn34disc/packaging/render_model_config.py`.
Create `src/sn34disc/packaging/zip_package.py`.
Create `src/sn34disc/packaging/package_manifest.py`.
Package manifest must expand `logit_parity_status` into `max_abs_diff`, `mean_abs_diff`, `prediction_agreement`, `dtype`, `tolerance`, and `status`.
Submission registry must include `slot_id`, `slot_role`, and `previous_zip_path_for_rollback`.
Create `scripts/preflight_image.sh`.
Preflight should validate files.
Preflight should validate imports.
Preflight must run import validation before every ZIP.
Preflight must reject packages that import `peft`, `os`, `sys`, `subprocess`, `requests`, `pickle`, `multiprocessing`, or use `eval` or `exec`.
Preflight should run offline test.
Offline test must use uint8 `[B, 3, H, W]` image tensors.
Offline test must cover batch sizes `1`, `2`, `4`, and `8`.
Offline test must run CPU first.
Offline test must run GPU if available.
Offline test must check fp32 when supported.
Offline test must check bf16 when supported.
Offline test must not use fp16 for DINOv3 by default.
Offline test must fail on NaN.
Offline test must fail on Inf.
Preflight should run logit parity when training model exists.
Preflight should run GASBench debug.
Preflight should run GASBench small.
Preflight should compute hash.
Preflight should not push unless explicitly told.

## Step 5: Build Data Audit And Manifest
Create `metadata/dataset_audit.csv`.
Create `src/sn34disc/data/read_gasbench_configs.py`.
Create `src/sn34disc/data/build_manifest.py`.
Create `src/sn34disc/data/download_hf.py`.
Create `src/sn34disc/data/dedupe_images.py`.
Create `src/sn34disc/data/sample_balanced.py`.
Create `src/sn34disc/data/targeted_augmentation.py`.
Create `src/sn34disc/data/provenance_extractor.py`.
Use `c2pa-python` for offline C2PA extraction when available.
Do not import `c2pa-python` in submitted `model.py`.
Write C2PA/provenance output as parquet manifest columns only.
Create Tier 0 image manifest for `gasstation/gs-images-v3`.
Create Tier 1 real manifest.
Create Tier 1 synthetic manifest.
Create Tier 1 semisynthetic manifest.
Create validation manifest.
Create proof-only balanced slice for local pipeline validation.
Mark proof-only slices as not eligible for serious training or mainnet push.
Before serious training, pass the synthetic coverage gate.
Require at least `5000` real images before serious training.
Require at least `5000` pure synthetic images before serious training.
Require at least `1000` semisynthetic or hard-case images before serious training.
Require at least `5` synthetic generator families before serious training.
Require at least `2` GAS-Station weeks when available before serious training.
Reject final training if positive class is mostly one semisynthetic dataset.
Reject final training if pure synthetic coverage is only GAS-Station smoke/debug data.
Keep proof metrics separate from candidate metrics in reports and registries.
Record dataset license.
Verify NTIRE 2026 license at `https://www.codabench.org/competitions/12761/` before using NTIRE data.
Record gated status.
Record HF revision.
Record sample count.
Record sample cap.
Record sha256 when local.
Record pHash for images.
Use immutable manifest filenames.

## Step 6: Build Metrics And Evaluation
Create `src/sn34disc/training/metrics.py`.
Implement accuracy.
Implement balanced accuracy.
Implement MCC.
Implement Brier.
Implement SN34 approximation.
Implement per-dataset metrics.
Implement per-media-type metrics.
Implement semisynthetic FNR.
Implement real FPR.
Implement synthetic FNR.
Implement ECE.
Create tests against GASBench metric behavior.
Create `src/sn34disc/benchmark/parse_results.py`.
Create `src/sn34disc/benchmark/compare_runs.py`.
Create failure report generator.
Do not trust model validation until metrics are tested.

## Step 7: Build V1 Frozen DINOv3 Baseline
Create `src/sn34disc/models/dinov3_binary.py`.
Create `src/sn34disc/models/inspect_backbone_config.py`.
Inspect DINOv3 processor.
Record mean and std.
Record patch size.
Record hidden size.
Record register token behavior if available.
Freeze backbone.
Train binary head.
Test CLS-only.
Test CLS plus mean patch.
Test token-ranked pooling if ready.
Use balanced sampling.
Use moderate augmentations.
Train 1 to 3 epochs first.
Validate on all required splits.
Calibrate.
Record frozen-probe run as proof if trained on proof-only data.
Do not promote proof-only DINO metrics to push decision.
Use proof-only DINO metrics to validate code, loaders, metrics, and calibration only.
Move to broader synthetic coverage before DINOv3-L, full fine-tune, ensemble, or push packaging.
Package.
Benchmark debug and small.
Use frozen probe as real candidate if it performs well.

## Step 8: Build V1.5 LoRA Candidate
Create `src/sn34disc/models/dinov3_lora.py`.
Create LoRA training config.
Train LoRA adapters and head.
Use rank 16 or 32.
Use alpha 32 or 64.
Use attention projections first.
Use brier-aware loss.
Use distortion curriculum.
Use hard negatives.
Merge LoRA for export.
Run logit parity.
Require logit parity for merged-LoRA exports.
Require logit parity for fully fine-tuned exports.
Use max absolute logit difference tolerance `1e-4` for fp32.
Use max absolute logit difference tolerance `5e-3` for bf16.
Run import validation.
Run offline package test.
Run GASBench debug.
Run GASBench small.
Run GASBench full if small passes.
Do not push if LoRA does not beat frozen baseline by SN34.

## Step 9: Build Calibration And Gates
Create `src/sn34disc/models/calibrator.py`.
Create held-out calibration split.
Fit temperature.
Fit optional bias.
Report before/after Brier.
Report before/after SN34.
Reject bad calibration.
Embed calibrator in package.
Add no-push gates:
Package load fails.
Import validation fails.
Offline package test fails.
Logit parity fails.
Debug fails.
Small fails.
Small accuracy below `85%`.
Brier near random.
Runtime too close to timeout.
Semisynthetic FNR explodes.
Real FPR explodes.
Full SN34 regresses.
GAS-Station-only score is poor.

## Step 10: Benchmark And Push
Run debug.
Run small.
Run full.
Run GAS-Station-only with latest data.
Parse results.
Generate benchmark report.
Generate package manifest.
Confirm package hash.
Confirm wallet.
Confirm hotkey.
Confirm hotkey registration on netuid 34.
Confirm vertical.
Push manually if gates pass.
Record upload response.
Record `submissions_used`.
Record `submissions_max`.
Record `slot_id` if `submissions_max == 3`.
Record `slot_role`.
Record `previous_zip_path_for_rollback`.
Record model metadata.
Run `gascli d perf`.
Poll until terminal status.
Archive all outputs.

## Step 11: Weekly Refresh Loop
Download latest GAS-Station data.
Use `gasbench download --gasstation-only --num-weeks 4`.
Update manifest.
Compute freshness delta.
Run drift monitor.
Select hard examples.
Maintain replay buffer.
Fine-tune from champion.
Calibrate.
Benchmark.
Compare to deployed.
Push only if improved.
Write weekly report.
Keep previous ZIP.
Keep previous hash.
Keep rollback plan.

## Step 12: Expand Architecture
Only after Step 10 works, build token-ranking and MAC head if not already deployed.
Only after one-expert image works, build two-expert image.
Only after two-expert works, build GLASS or locate-then-examine.
Only after DINOv3 route is stable, test MetaCLIP2.
Only after image pipeline is stable, start human image vertical.
Only after image pipeline is stable, start video frame baseline.
Only after video baseline exists, start audio baseline.
Only after ensemble works, test distillation.
Only after supervised pipeline is strong, test RL metric optimizer.

## Immediate File List
Create `src/sn34disc/data/build_manifest.py`.
Create `src/sn34disc/data/download_hf.py`.
Create `src/sn34disc/data/dedupe_images.py`.
Create `src/sn34disc/data/sample_balanced.py`.
Create `src/sn34disc/data/provenance_extractor.py`.
Create `src/sn34disc/models/dinov3_binary.py`.
Create `src/sn34disc/models/dinov3_lora.py`.
Create `src/sn34disc/models/token_ranker.py`.
Create `src/sn34disc/models/calibrator.py`.
Create `src/sn34disc/models/two_expert_image.py`.
Create `src/sn34disc/models/glass_attention.py`.
Create `src/sn34disc/models/locate_then_examine.py`.
Create `src/sn34disc/models/dual_gating.py`.
Create `src/sn34disc/training/train_image.py`.
Create `src/sn34disc/training/losses.py`.
Create `src/sn34disc/training/metrics.py`.
Create `src/sn34disc/training/validate.py`.
Create `src/sn34disc/training/hard_negative_mining.py`.
Create `src/sn34disc/training/continual_learner.py`.
Create `src/sn34disc/training/knowledge_retention.py`.
Create `src/sn34disc/training/knowledge_distillation.py`.
Create `src/sn34disc/packaging/validate_imports.py`.
Create `src/sn34disc/packaging/test_offline_package.py`.
Create `src/sn34disc/packaging/check_logit_parity.py`.
Create `src/sn34disc/packaging/zip_package.py`.
Create `src/sn34disc/benchmark/run_gasbench.py`.
Create `src/sn34disc/benchmark/parse_results.py`.
Create `src/sn34disc/benchmark/leave_one_generator_out.py`.
Create `src/sn34disc/benchmark/transformation_gap.py`.
Create `src/sn34disc/benchmark/anti_forensic_tests.py`.
Create `src/sn34disc/monitoring/drift_monitor.py`.
Create `src/sn34disc/monitoring/gascli_perf.py`.
Create `src/sn34disc/monitoring/competitor_monitor.py`.
Create `src/sn34disc/monitoring/threshold_tracker.py`.
Create `src/sn34disc/monitoring/gpu_health.py`.

## First Week Schedule
Day 0: verify CLI, docs, versions, netuid, Safetensors, imports, scoring, and timeouts.
Day 1: create scaffold and V0 package.
Day 2: create data audit, manifest builder, and small image manifests.
Day 3: implement metrics, Brier-aware loss, and calibrator.
Day 4: train frozen DINOv3 baseline.
Day 5: package frozen baseline and run debug/small.
Day 6: train LoRA candidate and verify merge.
Day 7: run debug, small, GAS-Station-only, parse failures, and decide continue or hold.

## Second Week Schedule
Day 8: add token-ranking and MAC head.
Day 9: add semisynthetic gates and leave-one-generator-out validation.
Day 10: add drift monitor and GAS-Station week analysis.
Day 11: retrain V1.6 with hard negatives.
Day 12: calibrate and benchmark small.
Day 13: benchmark full and GAS-Station-only.
Day 14: package, preflight, and push only if all gates pass.

## Third Week Schedule
Day 15: train high-resolution or robustness Expert B.
Day 16: test GLASS or local crop route.
Day 17: compare Expert A and Expert B.
Day 18: implement logit fusion.
Day 19: tune fusion weights.
Day 20: calibrate fused model.
Day 21: full benchmark and push decision.

## Fourth Week Schedule
Day 22: monitor network results.
Day 23: pull fresh GAS-Station data.
Day 24: run drift analysis.
Day 25: retrain with replay buffer.
Day 26: benchmark candidate.
Day 27: push only if improved.
Day 28: start human image or video baseline only if image operations are stable.
Day 29: write model/data cards.
Day 30: review economics, runtime, rank gap, and next-month research.

## Final Rule
If a task does not improve package correctness, data correctness, metric correctness, calibration, benchmark score, runtime safety, or operational reliability, it is not a priority before the first credible push.

## Command Templates
Use `cd /home/sina/projects/BitMind_discriminator/bitmind-subnet` before BitMind commands.
Use `source .venv/bin/activate` if using BitMind virtualenv.
Use `gascli d push --help` to verify push interface.
Use `gascli d perf --help` to verify performance interface.
Use `cd /home/sina/projects/BitMind_discriminator/gasbench` before local GASBench development.
Use `gasbench run --help` to verify benchmark interface.
Use `gasbench download --help` to verify data download interface.
Use `gasbench run --image-model ./candidate --debug --cache-dir /data/sn34/gasbench_cache --results-dir ./artifacts/benchmarks`.
Use `gasbench run --image-model ./candidate --small --cache-dir /data/sn34/gasbench_cache --results-dir ./artifacts/benchmarks`.
Use `gasbench run --image-model ./candidate --full --cache-dir /data/sn34/gasbench_cache --results-dir ./artifacts/benchmarks`.
Use `gasbench run --image-model ./candidate --gasstation-only --download-latest-gasstation-data --cache-dir /data/sn34/gasbench_cache --results-dir ./artifacts/benchmarks`.
Use `gasbench download --gasstation-only --num-weeks 4`.
Use `gascli d push --image-model /path/to/image_detector.zip --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY --netuid 34 --vertical general`.
Use `gascli d perf --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY --modality image --vertical general`.

## V0 Checklist
`model_config.yaml` exists.
`model.py` exists.
`model.safetensors` exists.
`load_model` exists.
`load_model` returns module.
Model accepts uint8.
Model normalizes internally.
Model outputs logits.
Model outputs `[B,2]`.
No blocked import.
No blocked call.
Offline test passes.
Debug benchmark passes.
Package hash recorded.
Package manifest written.
V0 not pushed.

## V1 Frozen Baseline Checklist
Backbone ID recorded.
Processor mean recorded.
Processor std recorded.
Patch size recorded.
Resolution recorded.
Train manifest hash recorded.
Validation manifest hash recorded.
Frozen backbone verified.
Head architecture recorded.
Training config recorded.
Checkpoint hash recorded.
Validation metrics recorded.
Calibration split recorded.
Temperature recorded.
Brier before calibration recorded.
Brier after calibration recorded.
SN34 before calibration recorded.
SN34 after calibration recorded.
Package rendered.
Offline package test passed.
Logit parity passed.
GASBench debug passed.
GASBench small passed or failure report written.

## V1.5 LoRA Checklist
LoRA target modules recorded.
LoRA rank recorded.
LoRA alpha recorded.
Base model hash recorded.
Adapter checkpoint recorded.
Merged checkpoint recorded.
Merge script recorded.
Parity report recorded.
Brier-aware loss coefficient recorded.
Distortion policy recorded.
Hard-negative manifest recorded.
Validation score compared against V1.
Package rendered without training-only dependencies.
PEFT must not be imported by the submitted package.
DINOv3 forward uses bf16 or fp32, not fp16 by default.
GASBench debug passed.
GASBench small passed.
GASBench full attempted if small passed.

## Push Checklist
Candidate model ID selected.
Candidate package path selected.
Candidate package hash confirmed.
Candidate vertical confirmed.
Candidate modality confirmed.
Candidate slot role selected: `champion`, `candidate`, or `rollback`.
Candidate slot ID recorded if `submissions_max == 3`.
Previous rollback ZIP path recorded before push.
Do not re-implement `gascli d push`.
Do not re-implement presigned URLs, R2 upload, Epistula signing, or blockchain registration retries.
Use standard ZIP of `model_config.yaml`, `model.py`, and `*.safetensors`.
Debug benchmark passed.
Small benchmark passed.
Small accuracy above `85%`.
Small runtime below warning limit.
Full benchmark completed or deliberate exception documented.
GAS-Station-only benchmark completed.
Brier acceptable.
MCC acceptable.
SN34 improved or first credible candidate.
Semisynthetic recall acceptable.
Real false-positive rate acceptable.
Synthetic false-negative rate acceptable.
Package manifest complete.
Model card complete enough.
Rollback ZIP available.
Wallet verified.
Hotkey verified.
Hotkey registered.
Mainnet netuid confirmed.
Manual approval given.

## After-Push Checklist
Save terminal output.
Save upload response.
Save file hash.
Save R2 key if present.
Save blockchain metadata ID.
Save `submissions_used`.
Save `submissions_max`.
Run `gascli d perf`.
Record initial status.
Poll status.
Record terminal status.
Record network SN34.
Record network MCC.
Record network Brier.
Compare network result to local full.
Update submission registry.
Update model registry.
Write post-push report.

## Weekly Report Checklist
Report date.
Report current deployed model.
Report current package hash.
Report new candidate model.
Report new data added.
Report GAS-Station weeks included.
Report train manifest hash.
Report validation manifest hash.
Report training changes.
Report augmentation changes.
Report calibration changes.
Report local validation metrics.
Report GASBench debug result.
Report GASBench small result.
Report GASBench full result.
Report GASBench gasstation-only result.
Report semisynthetic metrics.
Report drift metrics.
Report runtime.
Report package size.
Report push decision.
Report reason for push or hold.
Report next actions.

## No-Go Conditions
No-go if package cannot load.
No-go if blocked import exists.
No-go if offline test fails.
No-go if logit parity fails.
No-go if model returns probabilities.
No-go if model returns wrong shape.
No-go if model expects float image input.
No-go if debug fails.
No-go if small fails.
No-go if small accuracy is below `85%`.
No-go if runtime is unsafe.
No-go if Brier is near random.
No-go if calibration worsens SN34.
No-go if full benchmark regresses versus champion.
No-go if semisynthetic recall collapses.
No-go if real false positives explode.
No-go if GAS-Station-only is much worse than static data.
No-go if package hash is missing.
No-go if wallet or hotkey is unverified.
No-go if rollback package is missing for non-first push.

## Backlog: High Priority
Implement import validator.
Implement offline package test.
Implement logit parity.
Implement SN34 metrics.
Implement Brier-aware loss.
Implement calibrator.
Implement manifest builder.
Implement dataset audit.
Implement benchmark parser.
Implement package manifest.
Implement drift monitor.
Implement token ranker.
Implement semisynthetic gates.
Implement leave-one-generator-out validation.
Implement transformation robustness metric.

## Backlog: Medium Priority
Implement two-expert model.
Implement high-resolution expert.
Implement GLASS route.
Implement locate-then-examine route.
Implement dual-gating fusion.
Implement MetaCLIP2 branch.
Use `facebook/metaclip-2-worldwide-huge-quickgelu` for primary MetaCLIP2.
Use `facebook/metaclip-2-worldwide-s16-384` only as distilled fallback.
Construct MetaCLIP2 with `transformers.MetaClip2Model`, not generic `CLIPModel`.
Implement human vertical manifest.
Implement video frame baseline.
Implement competitor monitor.
Implement threshold tracker.
Model practical threshold decay as about 140 epochs, approximately one week.
Prefer pushes when inferred threshold is near `S + epsilon`.
Avoid marginal pushes immediately after a leader bump.
Implement rollback runbook.

## Backlog: Research Priority
Implement knowledge retention.
Implement EWC or replay experiments.
Implement distillation.
Implement packed ensemble.
Implement orthogonal residual feature track.
Implement RL metric optimizer.
Implement evolutionary fusion.
Implement self-generation only if public/GAS data becomes insufficient.

## Definition Of Done For First Credible Push
The project scaffold exists.
The V0 package has proven the package path.
The dataset manifest path works.
The metrics match GASBench logic.
The first DINOv3 candidate is trained.
The candidate is calibrated.
The candidate is rendered as offline package.
The candidate passes import validation.
The candidate passes offline test.
The candidate passes logit parity.
The candidate passes debug.
The candidate passes small.
The candidate has acceptable runtime.
The candidate has a benchmark report.
The candidate has a package manifest.
The wallet and hotkey are verified.
The push is manually approved.

## Definition Of Done For Stable Operation
Weekly GAS-Station refresh works.
Drift monitor works.
Benchmark parser works.
Model registry works.
Package registry works.
Submission registry works.
Rollback package exists.
Champion/candidate comparison works.
Reports are generated every week.
Mainnet pushes are selective.
Image model improves or holds score across fresh data.
Video work starts only after image operation is stable.

## Detailed Step 1 Outputs
`artifacts/reports/day0_environment.md` exists.
`artifacts/reports/day0_gascli_push_help.txt` exists.
`artifacts/reports/day0_gascli_perf_help.txt` exists.
`artifacts/reports/day0_gasbench_run_help.txt` exists.
`artifacts/reports/day0_safetensors_spec.md` exists or is referenced.
`artifacts/reports/day0_allowed_imports.json` exists.
`artifacts/reports/day0_versions.json` exists.
`artifacts/reports/day0_dataset_counts.json` exists.
Day-0 report states whether Safetensors is active.
Day-0 report states whether ONNX is legacy.
Day-0 report states entrance threshold.
Day-0 report states timeouts.
Day-0 report states unknown package size limit.
Day-0 report states submission slots must be verified by upload response.

## Detailed Step 2 Outputs
`sn34_discriminator/README.md` exists.
`sn34_discriminator/pyproject.toml` exists.
`sn34_discriminator/.env.example` exists.
`sn34_discriminator/.gitignore` exists.
`sn34_discriminator/configs/data/image_tier0_gasstation.yaml` exists.
`sn34_discriminator/configs/data/image_tier1_core.yaml` exists.
`sn34_discriminator/configs/data/image_tier2_broad.yaml` exists.
`sn34_discriminator/configs/data/video_tier1_core.yaml` exists.
`sn34_discriminator/configs/data/audio_tier1_core.yaml` exists.
`sn34_discriminator/configs/train/image_v0_tiny.yaml` exists.
`sn34_discriminator/configs/train/image_v1_frozen_probe.yaml` exists.
`sn34_discriminator/configs/train/image_v15_dinov3_lora.yaml` exists.
`sn34_discriminator/configs/train/image_v16_token_ranked.yaml` exists.
`sn34_discriminator/configs/train/image_v2_two_expert.yaml` exists.
`sn34_discriminator/configs/model/package_image_288.yaml` exists.
`sn34_discriminator/configs/model/package_image_384.yaml` exists.
`sn34_discriminator/configs/model/package_video_16f.yaml` exists.
`sn34_discriminator/configs/benchmark/gasbench_debug.yaml` exists.
`sn34_discriminator/configs/benchmark/gasbench_small.yaml` exists.
`sn34_discriminator/configs/benchmark/gasbench_full.yaml` exists.
`sn34_discriminator/configs/benchmark/gasbench_gasstation_only.yaml` exists.

## Detailed Step 3 V0 Files
`packages/image_detector_v0/model_config.yaml` exists.
`packages/image_detector_v0/model.py` exists.
`packages/image_detector_v0/model.safetensors` exists.
`artifacts/packages/image_detector_v0_manifest.json` exists.
`artifacts/benchmarks/v0_debug/results.json` exists if GASBench writes it.
`artifacts/reports/v0_package_report.md` exists.
V0 package can be rebuilt from script.
V0 package is not hand-edited after generation unless change is recorded.

## Detailed Step 4 Package Tool Tests
Test import validator with valid model.
Test import validator rejects `peft`.
Test import validator with `os` import and expect failure.
Test import validator with `requests` import and expect failure.
Test import validator with `pickle` import and expect failure.
Test import validator with `eval` and expect failure.
Test offline package loader with V0.
Test offline package loader with empty Hugging Face cache.
Test offline package loader with deterministic tensor.
Test logit parity with V0.
Test zip package excludes caches.
Test package manifest contains hashes.

## Detailed Step 5 Dataset Audit Tasks
Add `gasstation/gs-images-v3`.
Add `nlphuji/flickr30k`.
Add `drawthingsai/megalith-10m`.
Add `bitmind/bm-eidon-image`.
Add `bitmind/Dalle-3-1M`.
Add `bitmind/JourneyDB`.
Add `bitmind/GenImage_MidJourney`.
Add `bitmind/klingai-images`.
Add `bitmind/ideogram-27k`.
Add `bitmind/face-swap`.
Add `bitmind/FakeClue`.
Add `Rapidata/bananamark-dataset`.
Add `deepfakesMSU/NTIRE-RobustAIGenDetection-val` if available and licensed.
Add license notes.
Add revision notes.
Add access notes.
Add sample caps.
Add risk levels.

## Detailed Step 6 Metric Test Cases
Perfect predictions should give high MCC and low Brier.
Random balanced predictions should give Brier near `0.25`.
All-one predictions should expose MCC failure.
Overconfident wrong predictions should have bad Brier.
Semisynthetic labels should map to synthetic for binary scoring.
Three-class legacy output should not be used for submitted model.
Calibration should not change argmax unless bias changes.
Temperature-only calibration should preserve argmax.
SN34 should fall if Brier worsens enough.
SN34 should fall if MCC worsens enough.

## Detailed Step 7 Frozen DINOv3 Experiments
Experiment A: DINOv3-B frozen CLS head.
Experiment B: DINOv3-B frozen CLS plus mean patch head.
Experiment C: DINOv3-L frozen CLS head.
Experiment D: DINOv3-L frozen MAC head.
Experiment E: DINOv3-L frozen token-ranked pooling.
Experiment F: DINOv3-L full fine-tune at 288 if A100/H100 budget allows.
Compare all on same validation.
Calibrate all with same calibration split.
Package only the best practical candidate.
If DINOv3-L is too slow, deploy DINOv3-B or ConvNeXt route first.

## Detailed Step 8 LoRA Experiments
Experiment A: rank 16 attention projections.
Experiment B: rank 32 attention projections.
Experiment C: rank 16 attention plus MLP if memory allows.
Experiment D: partial final blocks fine-tune if LoRA underperforms.
Use same manifest.
Use same validation.
Use same calibration.
Compare against frozen baseline.
Reject experiments that overfit GAS-Station and fail generator holdout.
For full fine-tune branch, compare against LoRA on identical data and validation.
For full fine-tune branch, require package parity before any push.

## Detailed Step 9 Robustness Experiments
Run clean validation.
Run Level 1 distortion validation.
Run Level 2 distortion validation.
Run Level 3 distortion validation.
Run Level 4 distortion validation.
Compute transformation gap.
Add hard cases from worst distortion family.
Run semisynthetic-only validation.
Run document validation if FakeClue/doc data is present.
Run face validation if human data is present.
Run GAS-Station recent week validation.
Run GAS-Station older week validation.

## Detailed Step 10 Full Benchmark Review
Open overall metrics.
Open records parquet.
Sort worst datasets by accuracy.
Sort worst datasets by SN34 if available.
Find overconfident false positives.
Find overconfident false negatives.
Find semisynthetic misses.
Find GAS-Station misses.
Find runtime bottlenecks.
Check skipped samples.
Check errors.
Check data download completeness.
Write push recommendation.

## Detailed Step 11 Rollback Drill
Before second push, simulate rollback decision.
Confirm previous ZIP path.
Confirm previous package hash.
Confirm previous model card.
Confirm previous benchmark report.
Confirm server slot behavior from `submissions_max`.
Write rollback command template.
Require manual confirmation.
Do not perform rollback drill on mainnet unless needed.

## Detailed Step 12 Expansion Gates
Start two-expert only if V1.5 package is stable.
Start GLASS only if two-expert runtime is acceptable.
Start MetaCLIP2 only if DINOv3 errors need heterogeneous branch.
Start human image only if general image flow is stable.
Start video only if image weekly loop is stable.
Start audio only if image and video do not consume all compute.
Start distillation only if teacher exists.
Start RL only if supervised candidates plateau.
Start self-generation only if failure analysis shows missing generator distributions not covered by GAS/public data.

## Required Runbooks
Create `docs/runbooks/day0_verification.md`.
Create `docs/runbooks/package_preflight.md`.
Create `docs/runbooks/push_mainnet.md`.
Create `docs/runbooks/rollback.md`.
Create `docs/runbooks/weekly_refresh.md`.
Create `docs/runbooks/gpu_rental.md`.
Create `docs/runbooks/error_analysis.md`.
Create `docs/runbooks/human_vertical.md`.
Create `docs/runbooks/video_phase.md`.
Create `docs/runbooks/audio_phase.md`.

## Required Reports
Create environment report.
Create data audit report.
Create manifest summary report.
Create dedupe report.
Create training report.
Create calibration report.
Create package report.
Create benchmark report.
Create failure report.
Create drift report.
Create weekly report.
Create push report.
Create post-push report.

## Stop Conditions
Stop if current repo docs contradict final plan.
Stop if package format changes.
Stop if allowed imports change and model uses risky import.
Stop if GASBench metric implementation changes.
Stop if `gascli d push` interface changes.
Stop if wallet/hotkey is not registered.
Stop if data license is unclear for core training data.
Stop if package requires network.
Stop if training silently uses validation data.
Stop if runtime exceeds safety margin.
Stop if mainnet push would be blind.

## Contract Verification TODO
Create `src/sn34disc/verification/current_contract.py`.
Verify active package format is Safetensors from current local docs/code.
Verify ONNX is legacy unless current CLI says otherwise.
Verify active output is binary `[B,2]` from current Safetensors spec.
Verify semisynthetic maps to synthetic in current constants.
Verify Brier is part of current `sn34_score`.
Verify `gascli d push` flags.
Verify `gasbench run` flags.
Verify entrance threshold.
Verify entrance timeout.
Verify full timeout.
Write `artifacts/reports/current_contract.json`.
Block training if contract verification fails.

## DINOv3 Normalization TODO
Run `AutoImageProcessor.from_pretrained(model_id)` in training environment for every DINOv3 checkpoint.
Extract `image_mean`.
Extract `image_std`.
Extract `crop_size`.
Write `artifacts/reports/backbone_config_<model>.json`.
Hard-code the resolved values into submitted `model.py`.
Do not assume ImageNet statistics.
Do not assume LVD-1689M variants share preprocessing.
Fail package preflight if training and package preprocessing differ.

## Controlled TTA TODO
Add optional TTA flag to package config.
Implement deterministic two-view TTA.
Benchmark no-TTA.
Enable TTA only if no-TTA package passes `gasbench --small` with at least `25` percent runtime margin.
Benchmark two-view TTA.
Benchmark three-view TTA only if two-view is safe.
Compare SN34.
Compare MCC.
Compare Brier.
Compare runtime.
Keep TTA disabled unless benefit is clear.

## Sandbox Edge-Case TODO
Test package with batch size 1.
Test package with batch size 2.
Test package with batch size 4.
Test package with batch size 8.
Test package on CPU if feasible.
Test package on GPU if available.
Test fp32 path.
Test bf16 path if supported.
Do not test DINOv3 fp16 as the default inference path.
Test package without `flash_attn`.
Test package with empty HF cache.
Test package with non-contiguous input tensor if feasible.
Test package output for NaN.
Test package output for Inf.
Test package deterministic repeatability.

## Streaming Data TODO
Add streaming option to `download_hf.py`.
Use streaming to inspect huge datasets.
Use streaming to produce small smoke manifest.
Record `source_access_mode`.
Switch to snapshot mode for serious training.
Require snapshot mode for final candidate training.
Forbid streaming mode for runs whose checkpoint will be benchmarked for push or pushed.
Record revision in both modes.
Do not require full dataset download for first pipeline validation.

## Cost Tracking TODO
Create `src/sn34disc/monitoring/cost_tracker.py`.
Record provider.
Record GPU type.
Record hourly rate.
Record start time.
Record stop time.
Record GPU hours.
Record total cost.
Record candidate count.
Record pushed count.
Compute cost per candidate.
Compute cost per pushed model.
Include cost in weekly report.

## Video Frame Sampling TODO
Implement first-N sampler.
Implement uniform sampler.
Implement keyframe/frame-difference sampler.
Benchmark sampler speed.
Compare validation metrics.
Use deterministic sampler for package inference.
Record `num_frames`.
Record sampler policy.

## Audio Verification TODO
Read GASBench audio config.
Record target sample rate.
Record target duration.
Inspect source sample rates.
Implement resampling.
Implement mono conversion.
Implement deterministic crop/pad.
Smoke test audio model input shape.

## Weekly Automation TODO
Create `src/sn34disc/monitoring/weekly_report.py`.
Load latest benchmark registry.
Load latest submission registry.
Load latest drift report.
Load latest cost report.
Run or ingest `gascli d perf`.
Run `drift_monitor.py` daily during weekly refresh windows.
Run `drift_monitor.py` weekly outside refresh windows.
Compare champion and candidate.
Flag score drop over `0.02`.
Flag rollback review over `0.03`.
Write markdown report.
Archive report.

## Continual Learning TODO
Implement replay-only baseline.
Build replay buffer from `5` to `15` percent of samples from each previous `4` GAS-Station weeks.
Balance replay buffer by class.
Balance replay buffer by generator family where metadata exists.
Include at least one sample from each generator family seen in the last `4` weeks when metadata allows.
Implement EWC baseline after replay works.
Implement k-FAC-style curvature regularization only after weekly loop is stable.
Compare old-week validation.
Compare new-week validation.
Compare semisynthetic validation.
Keep the simplest method that prevents forgetting.

## Knowledge Retention TODO
Implement frozen-teacher cosine retention loss.
Start with `lambda_retention ~= 0.05`.
Apply retention first on a fixed `5000` sample `nlphuji/flickr30k` slice.
Keep the retention probe out of training.
Record sha256 list for the retention probe.
Log retention loss separately.
Compare SN34 with and without retention.
Disable retention if SN34 worsens.
