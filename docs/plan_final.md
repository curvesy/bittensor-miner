# BitMind SN34 Discriminator Final Plan

## Status
This is the normalized final plan.
It replaces the decision logic in `docs/plan_v2_complite.md`.
Keep `docs/plan_v2_complite.md` as the research log.
Use this file as the execution source of truth.
Use `docs/architecture_final.md` for architecture details.
Use `docs/todos_final.md` for implementation steps and checklists.
Ignore stale three-class-output recommendations in older `plan_v2_complite.md` sections, especially the old numbered tail.
`plan_final.md` and `architecture_final.md` override the master research log on output shape, package format, scoring, and push commands.

## Current Truth
The target subnet is BitMind/GAS SN34.
The target role is discriminator miner.
The discriminator miner is not a live inference server.
The discriminator miner submits model artifacts.
Models are evaluated in BitMind/cloud infrastructure.
The mainnet netuid is `34`.
The local source for push behavior is `bitmind-subnet`.
The local source for benchmark behavior is `gasbench`.
The local source for packaging behavior is `gasbench/docs/Safetensors.md`.
The local source for reward behavior is `bitmind-subnet/docs/Incentive.md`.
The local source for discriminator workflow is `bitmind-subnet/docs/Discriminative-Mining.md`.
When old notes disagree with local repos, trust local repos.
When ONNX notes disagree with Safetensors docs, trust Safetensors docs.
When old multiclass notes disagree with current GASBench, use binary output.
When a research paper disagrees with SN34 constraints, treat research as optional.
When a plan section says "research track", do not block the first production submission on it.

## Do Not Violate
Do not submit ONNX.
Do not return probabilities from the submitted model.
Do not output `[B, 1]` unless a wrapper converts it to `[B, 2]` logits.
Do not train only on public static datasets.
Do not train only on GAS-Station.
Do not ignore semisynthetic content.
Do not use blocked imports in submitted `model.py`.
Do not use network calls in submitted `model.py`.
Do not use local cache paths in submitted `model.py`.
Do not let submitted `model.py` call remote Hugging Face IDs.
Do not rely on environment variables during package inference.
Do not include training data in ZIP files.
Do not include optimizer states in ZIP files.
Do not push before `gasbench --debug` passes.
Do not push before `gasbench --small` passes.
Do not push before offline package loading is proven.
Do not push before import validation passes.
Do not push before logit parity is proven.
Do not push before package hash is recorded.
Do not push weak models to mainnet just to test.
Do not build video before image packaging and scoring are stable.
Do not build audio before image is credible and video has at least a baseline.
Do not spend serious self-generation API budget before public/GAS-Station data pipeline works.

## Current Format
Competition submissions use Safetensors.
Local GASBench uses a model directory.
Network push uses a ZIP archive.
The directory must include `model_config.yaml`.
The directory must include `model.py`.
The directory must include one or more `.safetensors` files.
The ZIP must include the same files.
The submitted `model.py` must define `load_model(weights_path, num_classes)`.
The returned object must be a `torch.nn.Module`.
The model should run in eval mode.
The model should output raw logits.
The image output shape must be `[B, 2]`.
The video output shape must be `[B, 2]`.
The audio output shape must be `[B, 2]`.
The class order is `[real, synthetic]`.
Class `0` means real.
Class `1` means synthetic.
Semisynthetic is scored as synthetic.
Semisynthetic should be tracked separately in validation.

## Current Evaluation
The entrance exam is equivalent to `gasbench run --small`.
The network entrance exam requires at least `80%` average accuracy across submitted modalities.
The entrance exam timeout is `5100` seconds.
The full benchmark timeout is `18000` seconds per modality.
The full benchmark includes public datasets.
The full benchmark includes private holdouts.
The full benchmark includes weekly refreshed GAS-Station data.
Local full benchmark does not include private holdouts.
Local full benchmark is necessary but not sufficient.
Use at least a 25 percent runtime safety margin.
For local small, treat `3800` seconds as the practical warning limit.
For local full, treat `13500` seconds as the practical warning limit.
If runtime exceeds the warning limit, reduce model size, resolution, frame count, or TTA.

## Current Scoring
SN34 uses MCC and Brier.
MCC measures discrimination.
Brier measures calibration.
Brier random baseline is `0.25` for binary probability.
The formula uses `alpha=1.2`.
The formula uses `beta=1.8`.
Use `MCC_norm = ((MCC + 1) / 2) ** 1.2`.
Use `Brier_norm = max(0, (0.25 - Brier) / 0.25) ** 1.8`.
Use `sn34_score = sqrt(MCC_norm * Brier_norm)`.
Equivalent expanded form is `sn34_score = sqrt((clamp((MCC + 1) / 2, 0, 1) ** 1.2) * (max(0, (0.25 - Brier) / 0.25) ** 1.8))`.
Because `beta=1.8` is greater than `alpha=1.2`, calibration has more score leverage than raw discrimination at equal relative movement.
Optimize SN34, not only accuracy.
Report MCC, Brier, SN34, accuracy, balanced accuracy, ROC-AUC, PR-AUC, ECE, real FPR, synthetic FNR, and semisynthetic FNR.
Checkpoint selection should use validation SN34.
Calibration selection should use SN34 with Brier improvements.
Never accept a calibration change that hides class collapse.
Brier-aware loss is mandatory for serious candidates.
Post-hoc LogitCalibrator is mandatory for every pushed candidate.
The default LogitCalibrator has temperature plus two-class bias.
The calibrator is approximately four trainable scalar parameters.
Temperature-only calibration should preserve argmax.
Bias calibration may change argmax and must be validated against MCC.

## Current Submission Slots
Local discriminator docs say up to three models per modality per hotkey.
Local push code returns or reads `submissions_used`.
Local push code returns or reads `submissions_max`.
Treat three submissions per modality as documented but not operationally guaranteed.
Verify actual server behavior from the first upload response.
README language may imply one model per modality.
`Discriminative-Mining.md` states up to three models per modality per hotkey.
Commit `4f7519e` added vertical-specific upload behavior and reinforces that server response should be treated as live truth.
Trust the first real upload response before relying on three slots.
If `submissions_max == 1`, treat push as replacement-risk.
If `submissions_max == 3`, reserve one slot for champion, one for candidate, one for rollback or high-risk experiment.
If `submissions_max == 3`, slot 1 is champion and should not be touched casually.
If `submissions_max == 3`, slot 2 is rotating candidate.
If `submissions_max == 3`, slot 3 is rollback, distilled student, or high-risk architecture.
Record `submissions_used` after every push.
Record `submissions_max` after every push.
Do not design rollback strategy around multiple slots until the server confirms multiple slots.

## Primary Strategy
Start with image.
Image has the fastest iteration loop.
Image has the strongest DINOv3 evidence.
Image packaging is simpler than video.
Image gives a reusable backbone for later video.
Build the system as a model factory, not a one-time checkpoint.
The first milestone is package correctness.
The second milestone is a frozen DINOv3 baseline.
The third milestone is DINOv3 LoRA or partial adaptation.
The fourth milestone is calibration and GASBench benchmark.
The fifth milestone is a selective mainnet push.
The sixth milestone is weekly refresh.
The seventh milestone is two-expert image ensemble.
The eighth milestone is human image vertical.
The ninth milestone is video baseline.
The tenth milestone is audio baseline.

## First Production Target
The first production target is an image model for vertical `general`.
The first production package should be one DINOv3 expert.
Use DINOv3 ViT-L if hardware and package runtime allow.
Use DINOv3 ViT-B if hardware is limited.
Use frozen probe first.
Use LoRA second.
Use partial fine-tuning only if LoRA underperforms.
If serious A100/H100 budget exists, add a full fine-tune branch immediately after the frozen probe.
The aggressive first serious branch is DINOv3-L full fine-tune at 288 with Brier-aware loss, distortion curriculum, and LogitCalibrator.
LoRA remains the cheaper branch and should be compared against full fine-tune on the same validation splits.
Use brier-aware loss.
Use post-hoc temperature and optional bias calibration.
Use token-ranked pooling before expensive ensembles.
Use robust distortion curriculum.
Use GAS-Station freshness slices.
Use semisynthetic hard-case gates.
Do not include MetaCLIP2, GLASS, or two-expert fusion in the first package unless V1 is already stable.

## Month 1 Target
Week 1 proves tooling, data manifest, metrics, V0 package, frozen DINOv3, and first LoRA candidate.
Week 2 produces a strong one-DINO image candidate and pushes only if gates pass.
Week 3 tests two-expert or high-resolution expert.
Week 4 stabilizes weekly refresh, rollback, monitoring, and optionally starts human image or video baseline.
The month 1 success condition is not "many models".
The month 1 success condition is one reliable pipeline that can produce, validate, package, benchmark, push, and monitor discriminator models.

## Data Strategy
Use GASBench YAML configs as dataset inventory.
Use Hugging Face dataset IDs from `path` fields.
Use GAS-Station image data as Tier 0 freshness data.
Use BitMind curated real, synthetic, and semisynthetic datasets as Tier 1.
Use broader 34data and external datasets as Tier 2.
Use GASBench public data for training where license and access allow.
Use private holdout risk proxies: leave-one-generator-out, leave-one-domain-out, distortion robustness, and GAS-Station week split.
Every dataset must be auditable.
Every dataset must have a manifest row.
Every training run must reference immutable manifest hashes.
Every dataset used at scale must have a license/access audit row.
If license is unclear, mark risk as unknown and avoid heavy reliance.
If gated, record approval.
If only for evaluation, mark evaluation-only.

## Image Data Priority
Tier 0 image data is `gasstation/gs-images-v3`.
Tier 1 real includes `nlphuji/flickr30k`, `drawthingsai/megalith-10m`, `bitmind/bm-eidon-image`, `bitmind/celeb-a-hq`, `bitmind/ffhq-256`, `bitmind/MS-COCO-unique-256`, `bitmind/open-image-v7-256`, `detection-datasets/fashionpedia`, `bitmind/AFHQ`, and `bitmind/lfw`.
Tier 1 synthetic includes `bitmind/Dalle-3-1M`, `bitmind/JourneyDB`, `bitmind/GenImage_MidJourney`, `bitmind/klingai-images`, `bitmind/ideogram-27k`, `bitmind/SyntheticFacesHQ`, `bitmind/Deepfake-leonardo-stablecog`, `bitmind/bm-aura-imagegen`, `bitmind/bm-imagine`, `jackyhate/text-to-image-2M`, `Andrew613/PICA-100K`, `bitmind/Nano-banana-150k`, `Rapidata/bananamark-dataset`, and `ComplexDataLab/OpenFake`.
Tier 1 semisynthetic includes `bitmind/face-swap` and `34data/receipts-i2i`.
Tier 2 real includes Caltech, DTD, food, medical, scene, face, document, plant, animal, and receipt datasets listed in GASBench configs.
Tier 2 synthetic includes 34data fake animal, receipt, SDXL, Midjourney, stable-imagenet, and related broad-generator sets.
FakeClue should be used for document, satellite, face manipulation, and artifact-category analysis.
Bananamark should be used as synthetic or semisynthetic hard-case data.
NTIRE 2026 public validation should be used as optional external robustness evaluation.

## Initial Data Mix
Start V1 with 40 percent real.
Start V1 with 40 percent synthetic.
Start V1 with 20 percent semisynthetic labeled synthetic.
For aggressive GAS-focused runs, target around 30 percent of training samples from fresh or recent GAS-Station.
The 30 percent GAS-Station mix is a target, not a protocol rule.
Use the 30 percent target because the benchmark evolves through the GAS adversarial loop, not because validators publish this weight.
Balance fresh GAS-Station with replay from older weeks to avoid forgetting.
Cap each dataset to avoid dominance.
Use dataset-balanced sampling.
Use class-balanced sampling.
Use generator-family-balanced sampling when metadata exists.
Keep separate validation splits.
Never train on final validation.
Never train on benchmark rows created from private or unknown sources.
Deduplicate train versus validation.
Deduplicate near-duplicates with perceptual hash.
Track duplicate groups instead of deleting raw files blindly.

## Validation Strategy
Create `val_static`.
Create `val_gas_recent`.
Create `val_gas_old`.
Create `val_semisynthetic`.
Create `val_distorted`.
Create `val_faces`.
Create `val_documents`.
Create `val_nature`.
Create `val_low_quality`.
Create `val_high_res`.
Create `val_human` if targeting human vertical.
Create leave-one-generator-out validation.
Create transformation robustness validation.
Create near-duplicate stability validation.
Report per-dataset metrics.
Report per-generator metrics.
Report per-week GAS-Station metrics.
Report semisynthetic recall.
Report real false-positive rate.
Report synthetic false-negative rate.
Report calibration curves.

## Architecture Strategy
Use DINOv3 as the main image backbone.
Use Hugging Face `transformers` for primary DINOv3 implementation.
Do not use DINOv3-IML as the project base.
Study DINOv3-IML only for LoRA and forensics ideas.
Study clean DINOv3 fine-tune repos only as references after license review.
Use frozen DINOv3 probe as a real baseline, not a toy.
Use LoRA as first adaptation method.
Use full fine-tuning as a serious alternative branch when compute allows.
Full fine-tuning must use the same package, parity, benchmark, and calibration gates as LoRA.
Merge LoRA into base weights for submitted package when feasible.
Use token-ranking to exploit patch tokens.
Use MAC-style head with CLS, register summary, mean patch, and token-ranked patch summary.
Use brier-aware loss.
Use temperature/bias calibrator.
Use distortion curriculum.
Use two-expert fusion only after one-expert package works.
Use GLASS or locate-then-examine only after two-expert route works.
Use MetaCLIP2 branch only after DINOv3 route is stable.
Use distillation later for runtime efficiency.
Use RL metric optimizer only as research after supervised pipeline is strong.

## Model Roadmap
V0 is tiny CNN package validation.
V1 is frozen DINOv3 binary head.
V1.5 is DINOv3 LoRA plus brier-aware loss plus calibration.
V1.5-FT is DINOv3-L full fine-tune plus brier-aware loss plus calibration for aggressive compute runs.
V1.6 is V1.5 plus token-ranked pooling and MAC head.
V1.7 is V1.6 plus robust distortion curriculum.
V2 is two DINOv3 experts with logit fusion.
V2.5 is V2 plus GLASS or global-local crop expert.
V3 is HEDGE-style staged DINOv3, high-resolution route, and MetaCLIP2 route.
V3.5 is V3 plus dual-gating fusion.
V4 is continual-learning and orthogonal-feature research.
V5 is distilled runtime-efficient student.

## Packaging Strategy
Package must be fully offline.
Package must include all needed architecture/config/weights.
Package must not rely on Hugging Face cache.
Package must not call `from_pretrained` with remote ID inside `model.py`.
Package may use local config if bundled.
Package should hard-code mean/std after processor inspection.
Package should load weights with `safetensors.torch.load_file`.
Package should use strict state-dict load unless documented.
Package should run in eval mode.
Package should normalize `uint8` inside `forward`.
Package should output logits.
Package should be deterministic in eval mode.
Package should pass static import validation.
Package should pass offline package test.
Package should pass logit parity test.
Logit parity is required for merged-LoRA exports.
Logit parity is required for fully fine-tuned exports.
The max absolute logit difference tolerance is `1e-4` for fp32 export.
The max absolute logit difference tolerance is `5e-3` for bf16 export.
Package should have a package manifest.
Package should have a SHA256 hash.
Package should be benchmarked as directory before zipping.
ZIP should include only required package files.

## Benchmark Strategy
Run `gasbench run --image-model ./candidate --debug` first.
Run `gasbench run --image-model ./candidate --small` second.
Run `gasbench run --image-model ./candidate --full` third when ready.
Run `gasbench run --image-model ./candidate --gasstation-only --download-latest-gasstation-data` before final push.
Use fixed seed where available.
Use cached data for repeatability.
Use latest GAS-Station for final freshness check.
Parse `results.json`.
Parse `summary.txt` if present.
Parse `records.parquet`.
Generate failure reports.
Generate model comparison table.
Do not rely on a single scalar score.

## Push Strategy
Push manually after preflight.
Never push automatically from training.
Use `gascli d push --help` before first push each session.
Use `gascli d perf --help` before monitoring automation.
Push image with `gascli d push --image-model /path/to/image_detector.zip --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY --netuid 34 --vertical general`.
Use `--vertical human` only for image/video human models.
Never use human vertical with audio.
Record terminal output.
Record upload response.
Record model file hash.
Record R2 key if returned.
Record blockchain metadata ID.
Record `submissions_used`.
Record `submissions_max`.
Do not re-implement `gascli d push`.
Do not re-implement presigned-URL handling.
`gascli d push` handles presigned-URL requests, R2 upload, hash verification, blockchain registration retries, and Epistula signing.
Do not re-implement Epistula authentication.
The wallet hotkey is the credential and `gascli` signs requests automatically.
Do not re-implement `create_model_zip`.
Use a standard ZIP containing `model_config.yaml`, `model.py`, and `*.safetensors`.
Inspect `bitmind-subnet/gas/utils/model_zips.py` only if upload returns a structural ZIP error.
Run `gascli d perf` after push.
Poll until status is terminal.
Archive all results.

## Wallet And Mainnet Strategy
Verify wallet exists.
Verify hotkey exists.
Verify hotkey address.
Verify hotkey is registered on netuid `34`.
Verify enough balance for registration or burn if needed.
Verify chain endpoint.
Do not store coldkey secrets in the project.
Do not commit `.env` with real secrets.
Do not push from wrong hotkey.
Do not push from wrong wallet.
If using testnet, verify current testnet netuid first.
Do not rely on old testnet values.

## Weekly Operations
Every week pull latest GAS-Station data.
Use `gasbench download --gasstation-only --num-weeks 4` for recent window.
Use `gasbench download --gasstation-only` for current-week smoke checks.
Record ISO week directories.
Record sample counts by week.
Record generator metadata coverage.
Update manifest.
Run drift monitor.
Run targeted data selection.
Train candidate from champion checkpoint.
Use replay buffer from older weeks.
Calibrate candidate.
Benchmark candidate.
Compare against deployed model.
Push only if candidate improves SN34 without unacceptable Brier, semisynthetic, runtime, or private-holdout proxy regression.
Write weekly report.

## Research Appendix Policy
Research ideas are allowed but ranked.
Critical: Brier-aware loss, calibrator, import validator, offline package test, logit parity, GAS-Station refresh, drift monitor.
Critical: Day-0 static import validator wired as a hard pre-zip gate.
High: token ranking, MAC head, leave-one-generator-out, transformation robustness, semisynthetic gates.
Medium: two-expert fusion, high-resolution expert, GLASS, locate-then-examine, human vertical, competitor monitor.
Advanced: MetaCLIP2 branch, dual-gating, knowledge retention, distillation, packed ensemble.
Research only: RL metric optimizer, orthogonal residual features, self-generation, evolutionary fusion.
Do not let research-only ideas delay V0, V1, packaging, or first credible push.

## Final Decision
The plan is complete enough to implement.
The next action is not more web research.
The next action is to build the project scaffold and V0 package.
Then build manifest and metrics.
Then train frozen DINOv3.
Then train LoRA.
Then calibrate.
Then package.
Then benchmark.
Then push only if all gates pass.

## Execution Phase 0: Verification Artifacts
Create `artifacts/reports/day0_environment.md`.
Record current date.
Record machine hostname if useful.
Record Python version.
Record CUDA version.
Record GPU model.
Record GPU memory.
Record `bitmind-subnet` commit hash.
Record `bitmind-subnet/VERSION`.
Record `gasbench` commit hash.
Record `gasbench` package version.
Record `gascli d push --help` output.
Record `gascli d perf --help` output.
Record `gasbench run --help` output.
Record `gasbench download --help` output.
Record Safetensors required files.
Record allowed imports.
Record blocked imports.
Record entrance exam threshold.
Record entrance exam timeout.
Record full benchmark timeout.
Record submission slot ambiguity.
Record current selected netuid.
Record selected cache directories.
Record DINOv3 license acceptance status for `facebook/dinov3-vitb16-pretrain-lvd1689m`.
Record DINOv3 license acceptance status for `facebook/dinov3-vitl16-pretrain-lvd1689m`.
Record DINOv3 license acceptance status for `facebook/dinov3-vith16plus-pretrain-lvd1689m`.
Record DINOv3 license acceptance status for `facebook/dinov3-vit7b16-pretrain-lvd1689m`.
Record DINOv3 license acceptance status for `facebook/dinov3-convnext-tiny-pretrain-lvd1689m`.
Record DINOv3 license acceptance status for `facebook/dinov3-convnext-small-pretrain-lvd1689m`.
Record DINOv3 license acceptance status for `facebook/dinov3-convnext-base-pretrain-lvd1689m`.
Accept gated backbone terms before any training run that depends on that checkpoint.
Day-0 fails if a planned backbone is gated and unaccepted.
Verify in `bitmind-subnet/neurons/validator/` whether image, video, and audio reward pools are independent.
Verify in `bitmind-subnet/neurons/validator/` whether `vertical=human` is scored separately from `vertical=general`.
Grep `gasbench/src/gasbench/` for explicit augmentation constants before locking distortion defaults.
If benchmark augmentation constants exist, mirror those exact constants in training configs.
If no benchmark constants exist, use this plan's distortion ranges as defaults and do not call DeeperForensics values exact.
If any output conflicts with this plan, update this plan before writing code.

## Execution Phase 1: Scaffold Artifacts
The scaffold must exist before serious training.
The scaffold must make artifact ownership obvious.
The scaffold must prevent data from entering git.
The scaffold must prevent secrets from entering git.
The scaffold must isolate submitted package code from training code.
The scaffold must support image first.
The scaffold must leave room for video and audio.
The scaffold must include config-driven runs.
The scaffold must include registry files.
The scaffold must include runbooks.
The scaffold must include package templates.
The scaffold must include benchmark result directories.
The scaffold must include data audit files.
The scaffold must include model cards.
The scaffold must include data cards.

## Execution Phase 2: V0 Package Acceptance
V0 is accepted when it loads in GASBench.
V0 is accepted when it accepts uint8 image input.
V0 is accepted when it outputs `[B,2]` logits.
V0 is accepted when it uses no blocked imports.
V0 is accepted when offline package test passes.
V0 is accepted when `gasbench --debug` completes.
V0 is accepted when package manifest is generated.
V0 is accepted when package hash is recorded.
V0 is not judged by accuracy.
V0 is not pushed.
V0 is the template for all future package rendering.

## Execution Phase 3: Data Acceptance
Data is accepted when a manifest exists.
Data is accepted when a dataset audit row exists.
Data is accepted when label mapping is explicit.
Data is accepted when real/synthetic/semisynthetic source type is explicit.
Data is accepted when train/validation split is explicit.
Data is accepted when sample caps are explicit.
Data is accepted when dataset revision is recorded if possible.
Data is accepted when local files have hashes.
Data is accepted when images have pHash when feasible.
Data is accepted when GAS-Station week is recorded when available.
Data is rejected when license or access status is unknown for large-scale use.
Data is rejected when labels are ambiguous and cannot be resolved.
Data is rejected when duplicates leak validation.
Data is rejected when a single dataset dominates the initial training mix.

## Execution Phase 4: Metric Acceptance
Metrics are accepted when local MCC matches GASBench behavior on test cases.
Metrics are accepted when local Brier matches GASBench behavior on test cases.
Metrics are accepted when local SN34 formula uses `alpha=1.2`.
Metrics are accepted when local SN34 formula uses `beta=1.8`.
Metrics are accepted when semisynthetic maps to synthetic for binary scoring.
Metrics are accepted when semisynthetic recall is still reported separately.
Metrics are accepted when per-dataset metrics work.
Metrics are accepted when per-generator metrics work where metadata exists.
Metrics are accepted when calibration reports before and after values.
Metrics are rejected if accuracy is the only selection criterion.

## Execution Phase 5: V1 Acceptance
V1 is accepted when frozen DINOv3 training runs.
V1 is accepted when it trains on an audited manifest.
V1 is accepted when it validates on static and GAS-Station splits.
V1 is accepted when it reports MCC, Brier, and SN34.
V1 is accepted when calibration improves or preserves SN34.
V1 is accepted when package rendering works.
V1 is accepted when offline package test passes.
V1 is accepted when GASBench debug passes.
V1 is accepted when GASBench small passes.
V1 may become first deployed candidate if LoRA overfits.

## Execution Phase 6: V1.5 Acceptance
V1.5 is accepted when LoRA trains.
V1.5 is accepted when LoRA merge or adapter loading is proven.
V1.5 is accepted when package uses merged/exported weights and does not import PEFT.
V1.5 is accepted when logit parity passes.
V1.5 is accepted when validation SN34 beats V1.
V1.5 is accepted when GASBench small beats V1 or has better deployment tradeoff.
V1.5 is rejected if it improves accuracy but worsens Brier enough to lower SN34.
V1.5 is rejected if semisynthetic recall collapses.
V1.5 is rejected if runtime becomes unsafe.

## Execution Phase 7: Mainnet Candidate Acceptance
A mainnet candidate must pass debug.
A mainnet candidate must pass small.
A mainnet candidate should pass full.
A mainnet candidate must pass GAS-Station-only with latest data unless network/data access blocks it.
A mainnet candidate must have package hash.
A mainnet candidate must have package manifest.
A mainnet candidate must have benchmark report.
A mainnet candidate must have failure report.
A mainnet candidate must have model card draft.
A mainnet candidate must have rollback package available.
A mainnet candidate must have wallet and hotkey verified.
A mainnet candidate must have manual approval.

## Data Card Requirements
Each data card should describe dataset purpose.
Each data card should describe source.
Each data card should describe modality.
Each data card should describe label mapping.
Each data card should describe sample count used.
Each data card should describe sample cap.
Each data card should describe filtering.
Each data card should describe deduplication.
Each data card should describe license.
Each data card should describe known risks.
Each data card should describe split policy.
Each data card should describe whether data appears in training, validation, or both.
Each data card should describe whether data is freshness data, broad-domain data, hard-case data, or external evaluation data.

## Model Card Requirements
Each model card should include model ID.
Each model card should include parent model ID.
Each model card should include modality.
Each model card should include vertical.
Each model card should include architecture.
Each model card should include backbone.
Each model card should include resolution.
Each model card should include training manifest hash.
Each model card should include validation manifest hash.
Each model card should include checkpoint hash.
Each model card should include calibration artifact hash.
Each model card should include package hash.
Each model card should include parameter count.
Each model card should include ZIP size.
Each model card should include local debug status.
Each model card should include local small status.
Each model card should include local full status.
Each model card should include GAS-Station-only status.
Each model card should include push status.
Each model card should include known failures.
Each model card should include rollback package.

## Registry Requirements
`data_registry.parquet` records every dataset ingestion.
`model_registry.jsonl` records every trained model.
`benchmark_registry.jsonl` records every local benchmark.
`package_registry.jsonl` records every package.
`submission_registry.jsonl` records every network push.
`submission_registry.jsonl` must include `slot_id` when `submissions_max == 3`.
`submission_registry.jsonl` must include `slot_role` as `champion`, `candidate`, or `rollback`.
`submission_registry.jsonl` must include `previous_zip_path_for_rollback`.
`experiment_registry.jsonl` records every training run.
Registry rows must be append-only.
Registry rows must include timestamps.
Registry rows must include config paths.
Registry rows must include artifact hashes.
Registry rows must include status.
Registry rows must include failure reason when failed.
Registry rows must include notes when a manual decision is made.

## Hardware Decision Rules
If GPU memory is below 16 GB, use tiny V0 and possibly frozen features only.
If GPU memory is 16 GB to 24 GB, use DINOv3-B or frozen/LoRA DINOv3-L with small batches.
If GPU memory is 24 GB, test DINOv3-L LoRA at 224 or 288.
If GPU memory is 48 GB, test DINOv3-L LoRA at 288 and 384.
If GPU memory is 80 GB, test high-resolution expert and larger batch sizes.
Use rented A100 80GB for high-resolution experiments.
Use rented H100 only if the expected gain justifies cost.
Use spot rentals only for restartable runs.
Use on-demand rentals for long critical training.
Record GPU hours.
Record cost.
Stop expensive experiments that do not beat baseline early.

## Risk Register
Risk: local docs become stale.
Mitigation: Day-0 verification before implementation and before push.
Risk: package passes locally but fails sandbox.
Mitigation: strict import validator and offline test.
Risk: DINOv3 package tries to download from Hugging Face.
Mitigation: local config, bundled weights, empty-cache offline test.
Risk: LoRA merge changes logits.
Mitigation: logit parity test.
Risk: Brier worsens despite higher accuracy.
Mitigation: SN34-based selection and calibrator.
Risk: semisynthetic recall collapses.
Mitigation: semisynthetic gates and oversampling.
Risk: public benchmark overfit.
Mitigation: generator holdouts and GAS-Station week splits.
Risk: runtime exceeds entrance or full timeout.
Mitigation: runtime margins and early benchmark.
Risk: two-expert model is too heavy.
Mitigation: deploy one-expert first.
Risk: submission slots are misunderstood.
Mitigation: record `submissions_max` from server.
Risk: wrong wallet or hotkey.
Mitigation: mainnet runbook and manual approval.
Risk: latest GAS-Station drift reduces score.
Mitigation: weekly refresh and drift monitor.

## Research Ideas Moved To Appendix
DINOv3-IML is reference-only.
Self-generation is research-only for month 2 or later.
MetaCLIP2 is advanced branch after DINOv3 stability.
GLASS is V2.5 or V3.
Locate-then-examine is V2.5 or V3.
Dual-gating is V3.5.
Knowledge retention is weekly adaptation research.
Knowledge retention uses frozen-teacher cosine loss with initial coefficient `lambda_retention ~= 0.05`.
Disable knowledge retention if validation SN34 worsens.
Orthogonal residual features are research.
Packed ensembles are research.
RL metric optimizer is research.
Evolutionary fusion is research after grid search.
Distillation is useful after a strong teacher exists.

## Final Source Of Truth Rule
If `plan_v2_complite.md` conflicts with this file, use this file.
If old `plan_v2_complite.md` tail sections recommend three-class output, ignore them.
If `start.md`, `start_1.md`, `start_2.md`, `important_seatch.md`, `plan_1.md`, or older gap docs recommend ONNX or three-class output, treat them as stale unless current local code confirms them.
If `architecture_final.md` conflicts with this file, use this file for priority and use architecture file for implementation detail.
If `todos_final.md` conflicts with this file, use this file for rules and update TODOs.
If local repo docs conflict with this file, verify current code and update this file.

## Source Truth Matrix
`bitmind-subnet/docs/Discriminative-Mining.md` controls discriminator submission workflow.
`bitmind-subnet/docs/Incentive.md` controls reward interpretation.
`gasbench/docs/Safetensors.md` controls package format.
`gasbench/src/gasbench/cli.py` controls current local benchmark flags.
`gasbench/src/gasbench/benchmarks/utils/metrics.py` controls local metric implementation.
`gasbench/src/gasbench/benchmarks/utils/inference.py` controls logits/probability handling.
`gasbench/src/gasbench/constants.py` controls binary label mapping.
`gasbench/src/gasbench/dataset/configs/image_datasets.yaml` controls public image dataset inventory.
`gasbench/src/gasbench/dataset/configs/video_datasets.yaml` controls public video dataset inventory.
`gasbench/src/gasbench/dataset/configs/audio_datasets.yaml` controls public audio dataset inventory.
`gasbench/src/gasbench/dataset/configs/image_human_datasets.yaml` controls human image inventory.
`gasbench/src/gasbench/dataset/configs/video_human_datasets.yaml` controls human video inventory.
`bitmind-subnet/gas/cli.py` controls current `gascli` flags.
`bitmind-subnet/neurons/discriminator/push_model.py` controls upload and registration flow.
Official BitMind blogs explain GAS architecture and weekly adversarial loop.
GAS-Station Hugging Face organization is the freshness data source.
2026 DINOv3/NTIRE/HEDGE research informs architecture choices but does not override SN34 package constraints.
Old DeepWiki ONNX notes are treated as legacy unless current CLI reintroduces ONNX.
Old live-miner/axon notes are treated as legacy for discriminator mining unless current docs reintroduce live serving.

## Research Claims And How To Use Them
DINOv3+LoRA research supports LoRA as first adaptation path.
Frozen DINOv3 cross-generator research supports frozen probe as serious baseline.
Token-ranking research supports patch-token pooling before expensive ensembles.
NTIRE 2026 supports high-resolution robustness and transformation-heavy validation.
HEDGE supports staged DINOv3, high-resolution route, MetaCLIP2 route, and fusion.
GLASS supports global-local crop routing for Expert B.
PoundNet-style research supports knowledge-retention checks during fine-tuning.
Effort-style research supports orthogonal residual feature track as alternative to LoRA.
FeatDistill-style research supports teacher-student distillation after a strong ensemble.
Face-D2CL-style research supports replay and EWC for weekly refresh.
TADA-style research supports targeted data addition from failures instead of random bulk.
EvoAug-style research supports learned augmentation only after manual distortion curriculum works.
Packaged ensemble research supports calibration experiments after temperature scaling baseline.
RL metric optimization supports later fusion/calibrator tuning, not first training.
C2PA provenance supports analysis and weak-labeling only, not reliance at inference.

## Research Priority Matrix
Priority P0 means required before first serious push.
P0: Safetensors package path.
P0: binary logits.
P0: import validation.
P0: Day-0 static import validator wired as a hard pre-zip gate.
P0: offline package test.
P0: logit parity.
P0: SN34 metric implementation.
P0: Brier-aware calibration.
P0: GASBench debug and small.
P0: package hash and manifest.
P0: wallet and hotkey verification.
P1: frozen DINOv3 baseline.
P1: DINOv3 LoRA.
P1: DINOv3-L full fine-tune branch if compute allows.
P1: DINOv3 normalization extraction.
P1: token-ranking.
P1: MAC head.
P1: GAS-Station freshness refresh.
P1: semisynthetic validation gates.
P1: leave-one-generator-out validation.
P1: transformation robustness gap.
P1: benchmark parser.
P1: drift monitor.
P2: GLASS Expert B.
P2: ConvNeXt DINOv3 efficiency route.
P2: human image vertical.
P2: competitor monitor.
P2: threshold tracker.
P3: MetaCLIP2 branch.
P3: dual-gating fusion.
P3: locate-then-examine.
P3: knowledge retention.
P3: distillation.
P4: Effort orthogonal track.
P4: EvoAug.
P4: RL metric optimizer.
P4: self-generated training data.

## Exact Model Variant Policy
Use `facebook/dinov3-vitb16-pretrain-lvd1689m` for constrained hardware baseline.
Use `facebook/dinov3-vitl16-pretrain-lvd1689m` for first serious image model.
Use `facebook/dinov3-vith16plus-pretrain-lvd1689m` only after ViT-L path works.
Use `facebook/dinov3-vit7b16-pretrain-lvd1689m` only as high-end research with rented cluster.
Use DINOv3 ConvNeXt variants as efficiency routes when available and verified.
Use MetaCLIP2 only after DINOv3 route is stable.
Use `facebook/metaclip-2-worldwide-huge-quickgelu` for the MetaCLIP2 heterogeneous branch.
Use `facebook/metaclip-2-worldwide-s16-384` only as a distilled fallback.
Construct MetaCLIP2 through `transformers` `MetaClip2Model`, not generic `CLIPModel`.
Use CLIP ViT-L/14 only as fallback if MetaCLIP2 is unavailable or gated.
Do not start with DINOv3-7B because package size and runtime risk are too high.
Do not start with DINOv3-Huge because iteration speed matters more than theoretical maximum in week 1.
Do not start with a general VLM because SN34 requires efficient discriminative logits.
For an aggressive rented-GPU path, use ViT-L full fine-tune before ViT-H+.
For an aggressive rented-GPU path, use ViT-H+ as second expert after the ViT-L package path is proven.

## Exact First Image Path
Step 1 is V0 tiny CNN.
Step 2 is frozen DINOv3-B or DINOv3-L probe.
Step 3 is DINOv3-L LoRA if hardware allows.
Step 4 is DINOv3-L full fine-tune if hardware allows.
Step 5 is brier-aware loss.
Step 6 is calibrator.
Step 7 is token-ranked pooling.
Step 8 is robust distortion training.
Step 9 is GASBench small.
Step 10 is GASBench full.
Step 11 is GAS-Station latest-only benchmark.
Step 12 is mainnet push only if gates pass.
Step 13 is weekly refresh.

## Exact Data Priority Matrix
Tier 0 freshness is GAS-Station current and recent weeks.
Tier 0 must be used in validation.
Tier 0 should be used in training with replay balance.
Target roughly 30 percent Tier 0 freshness in aggressive image training runs.
Treat the 30 percent target as a tuning target, not a documented validator weighting.
Tier 1 real is BitMind and common real-image sources from GASBench.
Tier 1 synthetic is BitMind/GASBench curated synthetic generator data.
Tier 1 semisynthetic is face-swap, inpainting, document edits, and image-to-image manipulations.
Tier 1 hard-case data includes FakeClue and Bananamark.
Tier 2 breadth data covers animals, plants, food, medical, documents, faces, scenes, receipts, cars, and art.
Tier 2 generator diversity includes 34data synthetic and broad public generator datasets.
External evaluation data includes NTIRE 2026 validation and other robust AIGC detection challenge data.
Verify NTIRE 2026 dataset license at `https://www.codabench.org/competitions/12761/` before inclusion.
Self-generated data is optional research only after public/GAS data is exhausted.

## Exact Data Caps For First Runs
For V0, use no serious data.
For first tiny training test, use 1000 real and 1000 synthetic.
For V1 smoke training, use 10000 real, 10000 synthetic, and 2000 semisynthetic.
For V1 serious training, use up to 50000 real, 50000 synthetic, and 10000 to 25000 semisynthetic.
For V1 validation, use at least 5000 samples.
For V1 validation, include at least 1000 GAS-Station samples.
For V1 validation, include at least 1000 real samples.
For V1 validation, include at least 1000 non-GAS synthetic samples.
For V1 validation, include semisynthetic if available.
For later training, increase caps only after sampler, metrics, and package are stable.

## Semisynthetic Policy
Semisynthetic is binary label `1`.
Semisynthetic should never be collapsed silently in analysis.
Track semisynthetic source subtype.
Track face-swap separately.
Track inpainting separately.
Track document edits separately.
Track image-to-image edits separately.
Track video semisynthetic separately later.
Compute semisynthetic recall.
Compute semisynthetic Brier.
Compute overconfident semisynthetic false negatives.
No push if semisynthetic recall falls materially below baseline.
Oversample semisynthetic when recall lags.
Add semisynthetic hard cases from failure reports.

## Human Vertical Policy
Human vertical is a separate opportunity.
Human vertical is not first priority before general image works.
Human image can start after week 2 if general image pipeline is stable.
Human video can start after video baseline exists.
Human vertical should use human-specific GASBench configs.
Human vertical should emphasize faces, bodies, person scenes, face swaps, identity manipulation, and human video artifacts.
Human vertical should have separate model registry rows.
Human vertical should have separate package hashes.
Human vertical should use `--vertical human`.
Human vertical must never include audio.

## Video Policy
Video is phase two.
Video starts after image package, metrics, calibration, benchmark, and weekly refresh are stable.
Video V1 uses image encoder per frame.
Video V1 aggregates frame logits or features.
Video V2 adds temporal attention or transformer.
Video V3 adds motion consistency, frame-difference, flicker, and identity consistency.
Video semisynthetic must be separately tracked.
Video runtime must be measured early.
Video must pass small before push.
Video should not steal compute from first image success.

## Audio Policy
Audio is phase three.
Audio starts after image is credible and video has a baseline.
Audio V1 uses spectrogram CNN.
Audio V2 uses wav2vec2-like encoder.
Audio should track language diversity.
Audio should track speaker/source diversity.
Audio should calibrate logits.
Audio should pass small before push.
Audio should not use human vertical.

## Competitor And Economics Policy
Winner-take-all means weak submissions are low value.
Track own `gascli d perf` results.
Track visible leaderboard if available and allowed.
Track top score gap if available.
Track rank if available.
Track emissions context if available.
Competitor monitoring must compare against the selected modality and vertical pool, not the whole subnet.
If image/video/audio reward pools are independent, image candidates compete against image candidates only.
If `vertical=human` and `vertical=general` are separate pools, monitor them separately.
Track whether a local improvement is enough to matter economically.
Do not push marginal changes if package risk is high.
Do not push when candidate only improves a narrow public slice.
Do push when SN34 improves, Brier is stable, runtime is safe, and freshness performance is strong.
Record GPU cost per experiment.
Record rental provider if rented.
Record cost per candidate.
Stop expensive branches that do not beat baseline early.

## Rollback Policy
Always keep previous deployed ZIP.
Always keep previous deployed package hash.
Always keep previous benchmark report.
Always keep previous model card.
Always keep previous submission response.
If new model fails server entrance, diagnose before pushing again.
If new model scores worse, check whether re-push of previous ZIP is supported.
If multiple slots are confirmed, keep champion slot untouched where possible.
If multiple slots are not confirmed, treat each push as potentially replacing active state.
Rollback requires manual approval.
Rollback must record reason.
Rollback must update submission registry.

## WTA Timing Policy
Use threshold timing only as a push filter, not as a replacement for model quality.
The practical decay window is about 140 epochs, approximately one week.
Avoid pushing marginal candidates immediately after a leader bump.
Prefer pushing when the visible or inferred threshold is near `S + epsilon`, not near `S + boost`.
If the threshold is not visible, use leaderboard/perf history as a weak proxy.
Never delay a clearly superior model only for timing.
Never push a weak model only because timing looks favorable.
Record the timing rationale in the submission registry.

## Package Size Policy
Record ZIP size.
Record uncompressed size.
Record safetensors size.
Record parameter count.
Record expected VRAM.
Record load time.
Record one-batch latency.
Record full benchmark runtime.
Do not deploy two-DINO package before one-DINO package has size/runtime baseline.
Do not deploy DINOv3-7B package before server max size is known.
Do not assume package upload limit if docs do not state it.
If upload fails due to size, record exact error.
If upload warns due to size, record exact warning.

## DINOv3 Normalization Policy
Extract `image_mean` per checkpoint.
Extract `image_std` per checkpoint.
Extract `crop_size` per checkpoint.
Use `AutoImageProcessor.from_pretrained(model_id)` in the training environment for extraction.
Write the extracted values to `artifacts/reports/backbone_config_<model>.json`.
Hard-code the resolved values into submitted `model.py`.
Do not assume ImageNet statistics.
Do not assume all LVD-1689M DINOv3 variants use the same preprocessing.
Treat normalization mismatch as a package correctness failure.

## Import Validator Hard Gate
Static-parse submitted `model.py` before every ZIP.
Allow `torch`, `torch.nn`, `torch.nn.functional`, `torch.cuda.amp`, `torchvision`, `torchvision.models`, `torchvision.transforms`, and `torchaudio`.
Allow `transformers`, `timm`, `einops`, `safetensors`, `safetensors.torch`, and `flash_attn`.
Allow `PIL`, `PIL.Image`, `cv2`, `skimage`, and `decord`.
Allow `numpy`, `scipy`, `scipy.ndimage`, `scipy.signal`, `fvcore`, and `ultralytics`.
Allow only safe standard-library basics such as `math`, `functools`, `typing`, `collections`, `dataclasses`, `enum`, `abc`, and `pathlib`.
Reject `os`, `sys`, `subprocess`, `shutil`, `requests`, `socket`, `urllib`, `pickle`, `multiprocessing`, `concurrent`, `threading`, `peft`, `wandb`, `mlflow`, `joblib`, `eval`, and `exec`.
Reject `compile`, `__import__`, `getattr`, `setattr`, `globals`, and `locals`.
Run import validation before zipping every time.
No package can be pushed if import validation fails.

## External Data And Reference Policy
FakeClue is Tier 1 hard-case data.
Use FakeClue categories for analysis, not submitted model text logic.
Bananamark is synthetic or semisynthetic hard-case data.
NTIRE 2026 data is external evaluation or optional training if public and licensed.
NTIRE should not become the only validation target.
C2PA metadata should be extracted where available.
Use `c2pa-python` for offline C2PA extraction when available.
C2PA output should be stored as parquet manifest columns.
C2PA should be used for analysis and weak labels only.
C2PA should not be required at inference.
Submitted `model.py` must not import `c2pa-python`.
Reference repos may be studied.
Reference repo code must not be copied into submitted package without license and sandbox review.

## Final Expanded Verdict
This plan now includes the critical mechanics, architecture path, data path, packaging path, benchmark path, push path, monitoring path, rollback path, research priorities, and expansion gates.
The biggest remaining work is implementation.
If new docs or repo updates appear, update the final docs before coding against changed behavior.

## Legacy-Source Conflict Handling
Some secondary documentation still describes ONNX packaging, three-class model outputs, and MCC-only scoring.
The current local `gasbench/docs/Safetensors.md` states Safetensors is the current competition format.
The current local `bitmind-subnet/docs/Discriminative-Mining.md` states Safetensors is required and ONNX is no longer accepted.
The current local GASBench Safetensors spec requires `num_classes: 2`.
The current local GASBench constants map semisynthetic to synthetic for binary scoring.
The current local BitMind incentive docs include MCC and Brier in `sn34_score`.
Therefore the final plan remains Safetensors-first, binary-logits-first, and MCC+Brier-first.
Do not switch to ONNX unless current `gascli d push --help`, current BitMind repo docs, and current GASBench code reintroduce ONNX as active competition format.
Do not switch to three-class output unless current `gasbench/docs/Safetensors.md` and current inference code require `num_classes: 3`.
Do not remove Brier from training and model selection unless current `bitmind-subnet/docs/Incentive.md` and GASBench metrics remove Brier.
Day-0 verification must explicitly record these three decisions.
If a future source conflicts, trust current code over DeepWiki summaries.
If code and docs conflict, inspect the exact executable path before training.

## Controlled TTA Policy
Test-time augmentation is allowed only after baseline runtime is measured.
Default submitted model uses no TTA.
Candidate TTA mode uses two views first.
Candidate TTA views are original resized image and center crop or light high-quality resize.
Three-view TTA is maximum for month 1.
Do not use heavy TTA in first push.
Do not use random TTA in submitted model.
TTA must be deterministic.
TTA must preserve input contract.
TTA must output one fused `[B,2]` logit tensor.
TTA fusion happens in logit space.
TTA must be benchmarked against runtime warning limits.
TTA is enabled only after a no-TTA baseline of the same package passes `gasbench --small` with at least `25` percent runtime margin.
TTA is accepted only if SN34 improves and runtime remains safe.
TTA is rejected if Brier worsens materially.
TTA is rejected if package complexity increases sandbox risk.

## Model Edge-Case Policy
Submitted `model.py` must handle batch size `1`.
Submitted `model.py` must handle larger batch sizes without shape assumptions.
Submitted `model.py` must not assume CUDA is available.
Submitted `model.py` should run on CPU for package smoke tests if feasible.
Submitted `model.py` should use device from input tensor.
Submitted `model.py` should avoid unconditional `.cuda()`.
Submitted `model.py` should avoid unconditional `torch.cuda` calls in forward path.
Submitted `model.py` must handle uint8 image tensors.
Submitted `model.py` should handle grayscale-like inputs only if GASBench can provide them; otherwise detect and fail clearly in local tests.
Submitted `model.py` should not require `flash_attn`.
If `flash_attn` is used in training, package must have fallback or prove sandbox availability.
If `transformers` construction is used, package must be offline.
If `timm` construction is used, package must be offline.
No model should assume external tokenizer, processor, or config downloads.

## Environment Version Policy
Training environment should use PyTorch `2.7.1` or newer for DINOv3 work unless local tests prove an older version is correct.
Training environment should use `transformers` `4.56.0` or newer for native DINOv3 support unless local tests prove otherwise.
Training environment should use `timm` `1.0.20` or newer if using timm DINOv3 variants.
Training environment should use `safetensors` `0.4.0` or newer.
Training environment should use `kornia` for GPU augmentations.
Training environment may use `albumentations` for complex CPU augmentations.
Training environment may use `peft`, but submitted package must use merged/exported weights and must not import `peft`.
Record exact package versions in every training run.
Record exact CUDA version in every training run.
Record exact GPU model in every training run.
Do not use fp16 for DINOv3 forward by default because DINOv3 fp16 can produce NaN on some hardware.
Use bf16 as the preferred reduced precision path for DINOv3.
Use fp32 as fallback when bf16 is unavailable or unstable.
Offline package tests must verify no NaN and no Inf on fp32 and bf16 paths when both are supported.
Do not compare experiments across major framework version changes without noting it.

## Hugging Face Streaming Policy
Use Hugging Face streaming for first-pass inspection of huge datasets.
Use streaming for early smoke training when disk pressure is high.
Use streaming to validate schema before full download.
Do not require 500GB-scale local downloads before manifest logic is proven.
For final serious training, prefer cached immutable snapshots when feasible.
Final candidate training must use snapshot mode.
Streaming mode is forbidden for any run whose checkpoint will be benchmarked for push or pushed to mainnet.
Record whether a run used streaming or local cached data.
Record dataset revision even when streaming.
Do not mix streaming and cached data in one experiment without logging it.
Use streaming to estimate label distribution.
Use streaming to estimate corrupt sample rate.
Use streaming to build small initial manifests.

## Cost Amortization Policy
Every rented GPU run must have an expected deliverable.
Record hourly GPU price.
Record GPU hours.
Record total run cost.
Record number of candidate packages produced.
Compute `cost_per_candidate = total_cost / candidate_count`.
Compute `cost_per_pushed_model = total_cost / pushed_count` when applicable.
Compute expected value from score improvement only after network performance is known.
Do not rent H100 for experiments that can be screened on cheaper GPUs.
Use cheap screening runs before full runs.
Use expensive GPUs for high-resolution Expert B, large-batch LoRA, or final candidate training only.
Stop rented runs early if validation is below baseline.

## Video Frame Sampling Policy
Video V1 starts with uniform frame sampling.
Video V1 should test first-frames sampling only as baseline.
Video V1 should test uniform sampling over full clip duration.
Video V1 should test simple keyframe sampling if metadata or frame-difference extraction is cheap.
Video V2 may use learned attention over frame features.
Video V2 may sample more frames during training than inference.
Video package must keep frame count fixed by `model_config.yaml`.
Video inference must be deterministic.
Video frame sampling must be benchmarked for runtime.
Video validation must report performance by frame sampling strategy.
Video semisynthetic should be tracked separately.

## Audio Sample-Rate Verification Policy
Day-0 dataset audit must inspect GASBench audio config.
Record expected sample rate from `gasbench/docs/Safetensors.md`.
Record sample rates present in source datasets.
Training should resample to target sample rate.
Validation should use the same resampling path.
Package should accept GASBench audio input contract.
Do not assume all source data is already 16 kHz.
Do not mix 22.05 kHz, 44.1 kHz, and 48 kHz without explicit resampling.
Audio package should be smoke-tested with exact expected shape.

## Automated Monitoring Policy
Weekly report generation should be scripted.
Post-push monitoring should be scripted.
Rollback alerting should be scripted.
Run `drift_monitor.py` daily during the weekly refresh window.
Run `drift_monitor.py` weekly outside the refresh window.
If network SN34 drops by more than `0.03`, flag rollback review.
If network SN34 drops by more than `0.02`, flag investigation.
If Brier regresses materially, flag calibration review.
If `gascli d perf` status is failed, flag immediate package review.
If a candidate beats deployed locally but not on network, flag private-holdout mismatch.
Reports should be markdown.
Reports should link package hash, benchmark IDs, and submission IDs.

## Continual Learning Upgrade Policy
Replay buffer is required for weekly refresh.
Replay buffer should retain `5` to `15` percent of training samples from each of the previous `4` GAS-Station weeks.
Replay buffer composition must be class-balanced and generator-family-balanced where metadata exists.
Replay buffer must include at least one sample from every generator family observed in the previous `4` GAS-Station weeks when metadata allows.
Start with replay buffer before complex curvature methods.
EWC is acceptable as a first regularization baseline.
k-FAC-style curvature regularization is an advanced upgrade when weekly adaptation becomes central.
Do not implement k-FAC before V1.5 package and weekly refresh work.
Compare no-regularization, replay-only, EWC, and k-FAC-style methods on old-week and new-week validation.
Keep the method that improves new-week data without old-week collapse.
