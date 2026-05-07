# BitMind SN34 Deep Implementation HOW TODOs

## Purpose
This is the detailed implementation playbook for the SN34 BitMind discriminator project.
Use `docs/todos_final.md` as the short checklist.
Use this file when you need the exact "how", library choice, command shape, code shape, and acceptance gate.
Use `docs/plan_final.md` for policy.
Use `docs/architecture_final.md` for module boundaries.

## Current Decision
The tiny CNN V0 is optional.
Package proof is not optional.
If you do not want a tiny CNN, replace V0 with a DINO smoke package.
The DINO smoke package proves the same things: Safetensors loading, `model.py`, `model_config.yaml`, uint8 input, `[B,2]` logits, blocked-import safety, offline loading, and GASBench debug.
Do not start expensive DINOv3 training until the package path is proven.

## Source Rules
Local repo source of truth comes before old notes.
Current local `bitmind-subnet` and `gasbench` define package contract, CLI behavior, imports, metrics, and benchmark behavior.
Official docs define library APIs.
Use official docs for DINOv3, MetaCLIP2, PEFT, Safetensors, HF Datasets, Hugging Face Hub, PyTorch AMP, and scikit-learn calibration.
Do not copy code from third-party repos into the submitted package unless license and sandbox are clear.

## 2026 Library Stack
Training runtime uses PyTorch.
Vision foundation models use Transformers.
DINOv3 uses `AutoImageProcessor` and `AutoModel` or concrete DINOv3 classes.
MetaCLIP2 uses `MetaClip2Model` or `MetaClip2VisionModel`, not generic `CLIPModel`.
LoRA uses PEFT only in training, then merged/exported weights.
Weights use `safetensors.torch.save_file` and `safetensors.torch.load_file`.
Huge dataset inspection uses HF Datasets streaming.
Final candidate data uses snapshot or local cached immutable data.
Manifests use parquet through PyArrow or pandas.
Calibration diagnostics use scikit-learn references and project-native torch calibrator.
Experiment tracking can use MLflow outside the submitted package.
C2PA is offline only through `c2pa-python`.

## Step 1: Day-0 Repo And CLI Verification
Goal: freeze the live BitMind/GASBench contract before implementation.

1. Create `artifacts/reports/` before running any verification.
2. Record current date, hostname, Python version, CUDA version, GPU model, and GPU memory.
3. Record `git -C bitmind-subnet rev-parse HEAD`.
4. Record `cat bitmind-subnet/VERSION`.
5. Record `git -C gasbench rev-parse HEAD`.
6. Record `gasbench` package version from `gasbench/pyproject.toml`.
7. Save `gascli d push --help` to `artifacts/reports/day0_gascli_push_help.txt`.
8. Save `gascli d perf --help` to `artifacts/reports/day0_gascli_perf_help.txt`.
9. Save `gasbench run --help` to `artifacts/reports/day0_gasbench_run_help.txt`.
10. Save `gasbench download --help` to `artifacts/reports/day0_gasbench_download_help.txt`.
11. Read `bitmind-subnet/docs/Discriminative-Mining.md` and record that Safetensors ZIP is active.
12. Read `bitmind-subnet/docs/ONNX.md` and record ONNX as legacy unless current CLI says otherwise.
13. Read `gasbench/docs/Safetensors.md` and record required files: `model_config.yaml`, `model.py`, and `*.safetensors`.
14. Record `load_model(weights_path, num_classes=2, **kwargs)` as the required package entry.
15. Record image input contract as uint8 `[B,3,H,W]`.
16. Record video input contract as uint8 `[B,T,3,H,W]`.
17. Record audio input contract as float32 `[B,96000]`.
18. Record output contract as raw logits `[B,2]` with real `0` and synthetic `1`.
19. Confirm semisynthetic maps to synthetic in `gasbench/src/gasbench/constants.py`.
20. Copy the SN34 metric formula from `gasbench/src/gasbench/benchmarks/utils/metrics.py`.
21. Record allowed and blocked imports from current Safetensors docs.
22. Record DeeperForensics constants from `gasbench/src/gasbench/processing/transforms.py`.
23. Verify in `bitmind-subnet/neurons/validator/` whether reward pools are per modality and per vertical.
24. Write `artifacts/reports/day0_environment.md` and block coding if any critical contract changed.

Command template:

```bash
mkdir -p artifacts/reports
gascli d push --help > artifacts/reports/day0_gascli_push_help.txt
gascli d perf --help > artifacts/reports/day0_gascli_perf_help.txt
gasbench run --help > artifacts/reports/day0_gasbench_run_help.txt
gasbench download --help > artifacts/reports/day0_gasbench_download_help.txt
```

Acceptance gate:

```text
Proceed only if Safetensors ZIP, binary logits, MCC+Brier scoring, import allowlist, and benchmark commands are confirmed.
```

## Step 2: Create Project Scaffold
Goal: create a clean project layout that separates training code, package code, data, artifacts, and secrets.

1. Create `sn34_discriminator/` as the implementation root.
2. Create `src/sn34disc/` as the importable Python package.
3. Create `src/sn34disc/data/`.
4. Create `src/sn34disc/models/`.
5. Create `src/sn34disc/training/`.
6. Create `src/sn34disc/packaging/`.
7. Create `src/sn34disc/benchmark/`.
8. Create `src/sn34disc/monitoring/`.
9. Create `src/sn34disc/verification/`.
10. Create `configs/data/`, `configs/train/`, `configs/model/`, `configs/package/`, and `configs/benchmark/`.
11. Create `artifacts/reports/`, `artifacts/benchmarks/`, `artifacts/packages/`, `artifacts/registries/`, and `artifacts/calibration/`.
12. Keep large data under `/data/sn34/`, not in git.
13. Create `/data/sn34/hf_cache`.
14. Create `/data/sn34/gasbench_cache`.
15. Create `/data/sn34/datasets`.
16. Create `/data/sn34/checkpoints`.
17. Create `/data/sn34/manifests`.
18. Create `.env.example` with path variables and wallet variable names only.
19. Create `.gitignore` that excludes `.env`, caches, checkpoints, datasets, package ZIPs, and benchmark dumps.
20. Create `pyproject.toml` with training dependencies but keep submitted package dependencies controlled by GASBench allowlist.
21. Add `ruff` and `pytest` for local code quality.
22. Add `scripts/preflight_image.sh`, `scripts/train_image.sh`, and `scripts/run_gasbench_image.sh`.
23. Add empty append-only registries under `artifacts/registries/`.
24. Write `README.md` explaining direct-DINO smoke path and no-custom-push policy.

Recommended training dependencies:

```toml
dependencies = [
  "torch>=2.7.1",
  "torchvision>=0.22.1",
  "transformers>=4.56.0",
  "safetensors>=0.4.0",
  "datasets>=4.0.0",
  "huggingface-hub>=0.30.0",
  "pyarrow>=19.0.0",
  "pandas>=2.3.0",
  "scikit-learn>=1.7.0",
  "timm>=1.0.24",
  "einops>=0.7.0",
  "imagehash>=4.3.1",
  "c2pa-python>=0.29.0",
  "peft>=0.17.0",
  "accelerate>=1.8.0",
  "mlflow>=3.0.0",
  "ruff>=0.8.0",
  "pytest>=8.0.0"
]
```

Version caution:

```text
Local bitmind-subnet pins transformers 4.55.0, while DINOv3 support may require newer Transformers in training.
Use a separate training environment if needed.
The submitted package must be tested in the GASBench environment, not assumed compatible.
```

## Step 3: Build Package Smoke Path
Goal: prove the Safetensors package path before serious training.

1. Choose either tiny CNN smoke or DINO smoke.
2. If skipping tiny CNN, create `packages/image_detector_dino_smoke/`.
3. Create `model_config.yaml`.
4. Include `model.weights_file: model.safetensors`.
5. Include `model.num_classes: 2`.
6. Include `model.image_size` or package resolution.
7. Include preprocessing values copied from Day-0 DINO processor inspection.
8. Create `model.py` with only allowed imports.
9. Define `load_model(weights_path: str, num_classes: int = 2, **kwargs)`.
10. Return a `torch.nn.Module`.
11. In `forward`, accept uint8 `[B,3,H,W]`.
12. Cast inside `forward`, not before GASBench calls the model.
13. Normalize inside `forward`.
14. Resize or crop deterministically inside `forward` if model resolution differs from input.
15. Return raw logits `[B,2]`.
16. Never return softmax probabilities.
17. Save weights with `safetensors.torch.save_file`.
18. Load weights with `safetensors.torch.load_file`.
19. Test package with empty Hugging Face cache.
20. Test package without internet access.
21. Test batch sizes `1`, `2`, `4`, and `8`.
22. Test CPU first and GPU second if available.
23. Run `gasbench run --image-model packages/image_detector_dino_smoke --debug`.
24. Do not push smoke package.

Minimal package skeleton:

```python
import torch
from torch import nn
from safetensors.torch import load_file

class ImageDetector(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.430, 0.411, 0.296]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.213, 0.156, 0.143]).view(1, 3, 1, 1))
        self.head = nn.Linear(3, num_classes)

    def forward(self, x):
        x = x.to(device=self.mean.device, dtype=torch.float32) / 255.0
        x = (x - self.mean) / self.std
        return self.head(x.mean(dim=(2, 3)))

def load_model(weights_path: str, num_classes: int = 2, **kwargs) -> nn.Module:
    model = ImageDetector(num_classes=num_classes)
    state = load_file(weights_path, device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model
```

Acceptance gate:

```text
Smoke package passes import validation, offline package test, and GASBench debug.
```

## Step 4: Build Core Package Tools
Goal: make local preflight stricter than the server entrance exam.

1. Implement `src/sn34disc/packaging/validate_imports.py`.
2. Use Python `ast` instead of only regex.
3. Load allowlist and blocklist from `artifacts/reports/day0_allowed_imports.json`.
4. Reject blocked imports: `os`, `sys`, `subprocess`, `requests`, `pickle`, `multiprocessing`, `peft`, and other current blocked names.
5. Reject dynamic execution: `eval`, `exec`, `compile`, `__import__`, `globals`, and `locals`.
6. Reject training-only imports: `datasets`, `huggingface_hub`, `mlflow`, `wandb`, and `joblib`.
7. Implement `src/sn34disc/packaging/test_offline_package.py`.
8. Load `model.py` from the package directory, not from project source.
9. Set HF cache to an empty temp directory during offline test.
10. Run deterministic uint8 tensors through `load_model`.
11. Check output shape `[B,2]`.
12. Check output dtype is numeric and convertible to float32.
13. Check no NaN.
14. Check no Inf.
15. Check deterministic repeatability.
16. Implement `src/sn34disc/packaging/check_logit_parity.py`.
17. Compare training model and rendered package logits on identical tensors.
18. Require max abs diff `<=1e-4` for fp32.
19. Require max abs diff `<=5e-3` for bf16.
20. Implement `src/sn34disc/packaging/export_safetensors.py`.
21. Implement simple `zip_package.py` without custom upload logic.
22. Implement `package_manifest.py` with hashes, benchmark IDs, parity fields, slot fields, and size.
23. Wire all package tools into `scripts/preflight_image.sh`.
24. Make preflight fail closed, not warn-only.

AST validator core:

```python
import ast
from pathlib import Path

BLOCKED_IMPORTS = {"os", "sys", "subprocess", "requests", "pickle", "multiprocessing", "peft"}
BLOCKED_CALLS = {"eval", "exec", "compile", "__import__", "globals", "locals"}

def validate(path: str) -> list[str]:
    tree = ast.parse(Path(path).read_text())
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_IMPORTS:
                    errors.append(f"blocked import: {root}")
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in BLOCKED_IMPORTS:
                errors.append(f"blocked import: {root}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_CALLS:
                errors.append(f"blocked call: {node.func.id}")
    return errors
```

Acceptance gate:

```text
A package cannot be zipped if import validation, offline test, or parity test fails.
```

## Step 5: Build Data Audit And Manifest
Goal: make data reproducible, deduped, stratified, and license-aware.

1. Implement `src/sn34disc/data/read_gasbench_configs.py`.
2. Parse `gasbench/src/gasbench/dataset/configs/*.yaml`.
3. Extract dataset name, HF path, modality, media type, notes, and split.
4. Implement `src/sn34disc/data/download_hf.py`.
5. Use HF Datasets streaming only for schema inspection and small samples.
6. Use `huggingface_hub.snapshot_download` for final candidate datasets.
7. Record dataset revision for every source.
8. Record access date for every source.
9. Record license and gated status.
10. Implement `build_manifest.py` writing parquet.
11. Include `sample_id`, `dataset`, `revision`, `split`, `path`, `label`, `media_type`, `modality`, `generator_family`, `gasstation_week`, `sha256`, `phash`, `license`, and `source_access_mode`.
12. Implement exact sha256 dedupe first.
13. Implement pHash near-duplicate dedupe second.
14. Implement `provenance_extractor.py` using `c2pa-python` offline only.
15. Store C2PA/provenance as parquet manifest columns.
16. Never require C2PA at inference.
17. Build Tier 0 manifest for `gasstation/gs-images-v3`.
18. Build broad real manifest.
19. Build broad synthetic manifest.
20. Build semisynthetic manifest.
21. Build fixed validation manifest.
22. Build calibration manifest separate from validation.
23. Build leave-one-generator-out split definitions.
24. Write a data card for every source before training.

Manifest minimum:

```text
sample_id, dataset, dataset_revision, split, local_path, hf_path, label,
media_type, modality, generator_family, generator_model, generator_hotkey,
gasstation_week, width, height, sha256, phash, license, gated, c2pa_present,
provenance_json_sha256, source_access_mode, generator_family_type, deepfake_type
```

Data policy:

```text
Streaming is for inspection.
Snapshot/local cache is for pushable training.
Validation and calibration are disjoint.
GAS-Station freshness is targeted around 30 percent in aggressive image training, not treated as documented validator weighting.
```

Generator taxonomy:

```text
generator_family_type values:
  diffusion_unet, diffusion_dit, flow_matching, gan, autoregressive,
  var, face_swap, inpainting_edit, unknown

deepfake_type values:
  full_synthesis, face_swap, face_reenactment, document, satellite_remote,
  semisynthetic, localized_edit, unknown
```

Use these fields for B.2 audits, hard-bucket sampler diagnosis, replay balancing, LOGO grouping, and OOD failure analysis.

## Step 6: Build Metrics And Evaluation
Goal: match GASBench scoring closely enough that local model selection is meaningful.

1. Implement `accuracy`.
2. Implement `balanced_accuracy`.
3. Implement binary MCC.
4. Implement Brier score on synthetic probability.
5. Implement SN34 exactly with alpha `1.2` and beta `1.8`.
6. Implement ECE.
7. Implement real false-positive rate.
8. Implement synthetic false-negative rate.
9. Implement semisynthetic false-negative rate.
10. Implement per-dataset metrics.
11. Implement per-generator-family metrics.
12. Implement per-GAS-week metrics.
13. Implement per-distortion-level metrics.
14. Implement confidence histograms.
15. Implement reliability table.
16. Implement failure parquet writer.
17. Implement overconfident false-positive bucket.
18. Implement overconfident false-negative bucket.
19. Implement metric tests for perfect predictions.
20. Implement metric tests for random predictions.
21. Implement metric tests for all-one predictions.
22. Implement metric tests for overconfident wrong predictions.
23. Compare local metric output against GASBench output on a small run.
24. Block model selection if metric implementation disagrees with GASBench.

SN34 code:

```python
def sn34_score(mcc: float, brier: float, alpha: float = 1.2, beta: float = 1.8) -> float:
    import math
    mcc_norm = max(0.0, min(1.0, (mcc + 1.0) / 2.0)) ** alpha
    brier_norm = max(0.0, (0.25 - brier) / 0.25) ** beta
    return math.sqrt(mcc_norm * brier_norm)
```

Brier-aware loss:

```python
def brier_loss_from_logits(logits, labels):
    probs = logits.softmax(dim=-1)[:, 1]
    return ((probs - labels.float()) ** 2).mean()

loss = ce_loss + 0.25 * brier_loss_from_logits(logits, labels)
```

Acceptance gate:

```text
Do not trust validation until metric unit tests and one GASBench comparison pass.
```

## Step 7: Build DINOv3 Baseline
Goal: start with DINO directly while preserving package, metric, calibration, and benchmark discipline.

Current C.2 rule:

Do not jump straight from frozen probe to one giant training run. Use sequential greedy locking:

1. Done locally: run resolution sweep at `224`, `288`, `384`; follow-up tested `256/288/320/336` and `letterbox`.
2. Current local lock: `288 + squish` with per-resolution calibration.
3. Keep `448/512` for rental/debug timing only; do not spend more local RTX 3070 time there unless the package/runtime hypothesis changes.
4. Done locally: compare `cls`, `mac`, `attn_pool`, and `mil_topk`; current head lock is `mil_topk`.
5. Done locally: compare sampler off versus family-diverse hard sampler; current sampler lock is `hard_bucket`.
6. Current best local config is `DINOv3-L + 288/squish + mil_topk + forensic gamma=2.0 + hard_bucket + augmentation=off + layernorm + DCPT L2`.
7. Done locally: compare frozen versus LayerNorm-only tuning on exactly that current best config.
8. LayerNorm-only plus DCPT L2 won: locked SN34 `0.887507`, Brier `0.025732`, MCC `0.929341`, semisynthetic FNR `0.046512`.
9. Done: multi-slice validation, held-out-family evaluation, document replay check, C.2.11 calibration diagnostics, Block D package export, offline preflight, ZIP, and train-package parity. Next implementation/run is Block E GASBench debug with the current ZIP.
10. Retry augmentation only as JPEG/degradation-focused augmentation, not generic heavier L3/L4, because current L2 generic augmentation regressed.
11. Test canonical AugMix `m=3,w=3,d=-1` only as an optional augmentation ablation.
12. Test pairwise distortion consistency only after the base candidate is stable; reject if Brier/SN34 worsens.
13. Do not run a combinatorial grid.

1. Accept license for selected DINOv3 checkpoint.
2. Start with `facebook/dinov3-vitl16-pretrain-lvd1689m` if hardware supports it.
3. Use `facebook/dinov3-vitb16-pretrain-lvd1689m` if iteration speed or VRAM is constrained.
4. Use `AutoImageProcessor.from_pretrained(model_id)` in training environment.
5. Record `image_mean`.
6. Record `image_std`.
7. Record `crop_size`.
8. Record `do_resize` and size fields if exposed.
9. Use `AutoModel.from_pretrained(model_id)` for feature extraction.
10. Freeze backbone for first baseline.
11. Implement CLS head.
12. Implement CLS plus mean patch head.
13. Implement token-ranked pooling.
14. Implement MAC head: CLS, register summary, mean patch, token-ranked summary.
15. Implement attention pooling head over patch tokens.
16. Implement MIL top-k head: patch logits, top-k suspicious patches, mean top-k aggregation, global-logit fusion.
17. Read `num_register_tokens` from config when available.
18. Do not assume every checkpoint has register tokens.
19. Train only the head first.
20. Use balanced sampler from Step 5.
21. Upgrade sampler to preserve generator-family diversity before hard-bucket oversampling.
22. Use moderate distortions from GASBench/DeeperForensics constants when present.
23. Sweep focal gamma `1.0`, `1.5`, `2.0`; choose by calibrated SN34.
24. Use AdamW parameter groups: no weight decay on bias/norm/register tokens.
25. Use bf16 autocast on CUDA, grad clipping `1.0`, warmup plus cosine decay, and save-best by calibrated SN34.
26. Train 1 to 3 epochs for first baseline.
27. Validate on static, recent GAS, old GAS, semisynthetic, distorted, and generator-holdout splits.
28. Bootstrap calibrated SN34 with 1000 resamples before declaring a winner.
29. Fit calibrator after training and refit when resolution/head/tuning changes.
30. Render offline package with hard-coded preprocessing.
31. Run preflight, train-package parity at locked resolution, debug, small, and gasstation-only before any push decision.

Rental GPU rule:

1. First serious rental run stays DINOv3-L, because this is the model family already validated locally and package-size/runtime risk is known.
2. H100/A6000/A100 lets us train faster or larger, but it does not remove BitMind/GASBench package inference constraints.
3. DINOv3-H+ at `512`, DINOv3-7B, MetaCLIP2/SigLIP2/PE fusion, dynamic or mixed-size resolution, deep supervision, SCL, PPL, and LoRA-heavy branches are later Block F/F+ experiments after DINOv3-L clears D/E gates.
4. Submitted packages must still emit raw `[B,2]` logits, include the locked preprocessing, and pass parity at the locked resolution.
5. A 7B-class DINOv3 route is SN34-legal if the package loads offline, emits raw logits, passes parity, and finishes GASBench. Treat it as a serious measured rental lane after F.2 readiness, but ship it only if it beats H+@512 on SN34/Brier and passes runtime/ZIP gates.
6. Do not use arbitrary `1100` resolution. If very-high-resolution research is attempted, use deterministic ViT/16-friendly multiples such as `1024` or `1152`.
7. Mixed-size training is allowed in Block F with buckets such as `288/384/448/512`; package inference must lock one deterministic resolution or deterministic multiview schedule and then recalibrate.

DINO processor inspection:

```python
from transformers import AutoImageProcessor, AutoModel

model_id = "facebook/dinov3-vitl16-pretrain-lvd1689m"
processor = AutoImageProcessor.from_pretrained(model_id)
backbone = AutoModel.from_pretrained(model_id)
print(processor.image_mean, processor.image_std, processor.crop_size)
print(getattr(backbone.config, "num_register_tokens", 0))
```

Token split:

```text
Token 0 is CLS.
Next num_register_tokens are register tokens if present.
Remaining tokens are patch tokens.
Patch-token ranking starts after CLS/register removal.
```

Precision:

```text
Use bf16 on CUDA when stable.
Use fp32 fallback.
Do not use fp16 as default DINOv3 forward path.
```

## Step 8: Build LoRA Or Full Fine-Tune Candidate
Goal: improve beyond frozen DINO without breaking export, parity, runtime, or calibration.

0. Do not start rental training until Block E passes or the user explicitly approves a research rental.
1. Before rental, finish B.2.9 rental-grade data widening: more GAS weeks, broad GASBench domains, strict size-safe manifest, domain/generator/deepfake taxonomy, and all validation slices.
2. First rental candidate is DINOv3-L RSLoRA with LPT-style pairwise training.
3. Use LoRA before full fine-tune unless full FT is explicitly approved.
4. For DINOv3-L rental LoRA, start `r=32`, `alpha=64`, `use_rslora=True`.
5. Do not spend the first rental on `r=16` unless the user explicitly asks for a cheaper low-capacity sanity run.
6. Target attention and FFN/MLP linear modules if memory permits; fall back to q/k/v/o plus main MLP projections if all-linear is unstable.
7. Use MAC as the primary F.2 head; run `mil_topk` as the comparison branch.
8. Train with dynamic resolution buckets `{288,384,448}` and `squish`; after training, infer-sweep `{384,448,512}` with fresh calibration and GASBench timing.
9. Use LPT-style loss for F.2: clean/distorted pair, `CE_or_focal(clean) + CE_or_focal(distorted) + 0.25*Brier + 0.5*KL(clean, distorted) + 0.25*feature_MSE`.
10. Add AuxFFN feature correction for distorted features during training; do not export it unless the package explicitly uses it and parity passes.
11. Add supervised contrastive auxiliary loss with `scl_weight=0.05`; reduce or reject if Brier worsens.
12. Add deep supervision on the last 4 DINOv3 layers with dropout around `0.2` and total aux weight around `0.3`; final package inference uses only the final head.
13. Add PPL-style training as a hard F.2 default: Random Patch Replacement (`rpr_prob=0.5`, `rpr_patch_grid=4x4` to `8x8`) plus patch-wise contrastive learning (`patch_contrastive_weight=0.1` to `0.2`). Training-only, no package inference cost. Reference: ICLR 2026, arXiv 2504.01396. Targets few-patch bias; required for patch-token heads (MAC, mil_topk) to generalize across unseen generators.
14. Add low-weight pairwise AUC/ranking loss with `auc_weight=0.03` to `0.05`; reduce or reject if Brier/ECE worsens.
15. Use random-composition realistic degradation for the distorted view: JPEG/recompression, blur, resize/downscale-upscale, noise, speckle, organic moire, tone curve, color shift/jitter, brightness/contrast, spatial jitter, grayscale, pixelation, overlay blend, and crop/resize size simulation.
16. Sample distortion severity around Gaussian `mu=3`, `sigma=1` over bounded levels; keep the clean paired forward active.
17. Use hard-bucket, family-diverse, and GAS-week-capped sampling; keep GAS around `20–26%` of fake rows unless running a specific fresh-GAS specialization.
18. Use cosine schedule and warmup around 5 percent.
19. Use bf16 autocast if stable.
20. Use gradient checkpointing for large models.
21. Run raw / EMA / BEMA / SWA checkpoint race in the final phase and select only by calibrated SN34/Brier.
22. Keep clean validation active to catch over-augmentation.
23. Keep generator-holdout validation active to catch public overfit.
24. Save restartable checkpoints.
25. Merge LoRA with `merge_and_unload()` in training environment.
26. Save merged/exported weights as Safetensors.
27. Render package without importing PEFT.
28. Run logit parity against training model.
29. Reject if candidate does not beat the current alpha champion: SN34 `0.8723`, Brier `0.0296`.
30. F.2 target gate: SN34 improves and Brier <= `0.025`.
31. Reject if package runtime or size is unsafe.
32. For high-resolution branches, sweep `384`, `448`, and `512` with per-resolution calibration and GASBench timing before choosing a package default.
33. For multiview/TTA or expert-fusion branches, fuse evidence/logits before softmax, then recalibrate fused logits; never average probabilities.
34. After F.2 readiness and one DINOv3-L run, measure H+@512, DINOv3-7B, and MetaCLIP2/SigLIP2/PE fusion as separate rental lanes if compute is available.
35. For DINOv3-H+, start RSLoRA `r=32`, `alpha=64`; test `r=64`, `alpha=64` only if stable.
36. For DINOv3-7B, test `288` and `384` first; `512` only after timing smoke. Ship only if SN34 is at least `0.005` above H+, Brier is no worse, ZIP/upload is viable, and full 55k runtime has margin.
37. Keep PEFT out of submitted `model.py`; only merged Safetensors weights may enter the package.

PEFT merge:

```python
from peft import PeftModel

peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
merged_model = peft_model.merge_and_unload()
```

Important:

```text
Use the returned merged model.
Do not put PEFT in submitted model.py.
Do not push a LoRA adapter package.
```

Full fine-tune gate:

```text
A full fine-tuned model still needs the same parity test as merged LoRA.
Compare training model logits to rendered package logits.
```

## Step 9: Build Calibration And Gates
Goal: turn good logits into calibrated BitMind-friendly logits.

1. Create calibration split before training starts.
2. Keep calibration split out of training.
3. Keep calibration split out of final validation.
4. Fit temperature-only calibrator first.
5. Fit temperature plus two-class bias second.
6. Optimize NLL plus Brier or direct SN34 proxy.
7. Report Brier before calibration.
8. Report Brier after calibration.
9. Report MCC before calibration.
10. Report MCC after calibration.
11. Report SN34 before calibration.
12. Report SN34 after calibration.
13. Report per-slice Brier.
14. Report per-slice SN34.
15. Report reliability table.
16. Report confidence histogram.
17. Embed calibrator in package forward path.
18. Save calibrator parameters in Safetensors or package config.
19. Reject calibrator if SN34 worsens.
20. Reject calibrator if recent GAS Brier worsens materially.
21. Reject calibrator if semisynthetic recall collapses.
22. Add no-go gate for near-random Brier.
23. Add no-go gate for calibration/package parity mismatch.
24. Make calibration mandatory before push.
25. After temperature+bias calibration, test scalar logit-shift calibration from `arXiv:2602.01973` on target-style samples.
26. Compose scalar shift as `z_cal = z / T + bias - [alpha, -alpha]`.
27. Accept scalar shift only if Brier improves, no required slice regresses by more than `0.01` SN34, and train-package parity still passes.
28. Do not claim scalar shift guarantees Brier `0.020`; the paper reports accuracy gains, so local Brier/SN34 gates decide.

Calibrator:

```python
class LogitCalibrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, logits):
        temperature = self.log_temperature.exp().clamp(0.05, 10.0)
        return logits / temperature + self.bias
```

Policy:

```text
Brier beta is 1.8 and MCC alpha is 1.2.
Calibration is not optional.
Accuracy-only model selection is wrong for SN34.
```

## Step 10: Benchmark And Push
Goal: push only benchmarked, calibrated, rollback-safe packages.

1. Run preflight before every benchmark.
2. Run debug first.
3. Run small second.
4. Require small pass before full.
5. Require package runtime safety margin.
6. Run gasstation-only with latest data.
7. Run full when small and gasstation-only pass.
8. Parse `results.json` if present.
9. Parse `records.parquet` if present.
10. Generate failure report.
11. Generate benchmark comparison report.
12. Check Brier.
13. Check MCC.
14. Check SN34.
15. Check semisynthetic recall.
16. Check real false-positive rate.
17. Check runtime.
18. Check package size.
19. Decide slot role: champion, candidate, or rollback.
20. Confirm wallet and hotkey.
21. Confirm hotkey registration on netuid `34`.
22. Push manually with `gascli d push`.
23. Record live `submissions_used` and `submissions_max`.
24. Poll with `gascli d perf` and write post-push report.

Push command:

```bash
gascli d push \
  --image-model /path/to/image_detector.zip \
  --wallet-name YOUR_WALLET \
  --wallet-hotkey YOUR_HOTKEY \
  --netuid 34 \
  --vertical general
```

Do not do:

```text
Do not re-implement presigned URL request.
Do not re-implement R2 upload.
Do not re-implement Epistula signing.
Do not re-implement blockchain registration retry logic.
```

## Step 11: Weekly Refresh Loop
Goal: adapt to fresh GAS-Station data without forgetting older generators.

1. Pull latest GAS-Station data during refresh window.
2. Use `gasbench download --gasstation-only --num-weeks 4`.
3. Record ISO week.
4. Record new sample count.
5. Record generator metadata coverage.
6. Score current champion on new data.
7. Compute freshness delta.
8. Run drift monitor daily during refresh week.
9. Run drift monitor weekly otherwise.
10. Build replay buffer from previous four GAS-Station weeks.
11. Retain 5 to 15 percent from each previous week.
12. Balance replay by class.
13. Balance replay by generator family where metadata exists.
14. Include every generator family seen in previous four weeks when possible.
15. Fine-tune from champion checkpoint.
16. Use smaller LR than original training.
17. Stop early if old-week validation collapses.
18. Calibrate after refresh training.
19. Benchmark small.
20. Benchmark gasstation-only.
21. Benchmark full for serious candidate.
22. Compare to deployed champion.
23. Push only if all gates pass and WTA timing is sensible.
24. Write weekly report and archive rollback package.

Drift triggers:

```text
Accuracy drop >= 5 percentage points on any generator family.
Rolling SN34 drop >= 0.03.
Brier regression on recent GAS.
Semisynthetic false-negative spike.
```

Continual learning order:

```text
Replay-only first.
EWC second.
k-FAC-style regularization later.
Disable any method that improves new week while damaging old weeks.
```

## Step 12: Expand Architecture
Goal: add complexity only when failure analysis proves it is useful.

1. Promote MAC before expensive ensembles in Block F rental.
2. Keep `mil_topk` and token-ranking as comparison branches because they won locally, but do not make them the paid-rental default over MAC without evidence.
3. Add high-resolution DINOv3-H+ at `512` after DINOv3-L package/runtime is known.
4. Add DINOv3-7B as a serious measured rental lane when compute is available; do not ship it unless SN34/Brier/runtime beat H+.
5. Build Expert A as broad DINOv3-L/H+/7B RSLoRA route.
6. Build Expert B as heterogeneous MetaCLIP2/SigLIP2/PE route; high-resolution H+ can also be used as a second DINO route if fusion evidence supports it.
7. C-RADIOv4-H is optional F+ research only; do not make it the primary required Expert B unless it beats MetaCLIP2/SigLIP2/PE or DINO-only fusion.
8. Fuse evidence/logits late using `logit_fake - logit_real` per expert.
9. Learn fusion weights on calibration data.
10. Calibrate after fusion with T+bias and alpha.
11. Add MetaCLIP2 if errors decorrelate from DINOv3 or if Brier needs ensemble variance reduction.
12. Use `facebook/metaclip-2-worldwide-huge-quickgelu` as primary MetaCLIP2.
13. Use `facebook/metaclip-2-worldwide-s16-384` only as fallback.
14. Use `MetaClip2Model` or `MetaClip2VisionModel`.
15. Do not use generic `CLIPModel` for MetaCLIP2.
16. Add SigLIP2-giant as an A/B heterogeneous expert if MetaCLIP2 is weak or if compute allows parallel fusion candidates.
17. Add GLASS only if local crop failures dominate.
18. Add locate-then-examine only if suspicious-region evidence helps.
19. Add controlled TTA only after no-TTA small run has 25 percent runtime margin.
20. Distill ensemble into ConvNeXt or smaller ViT if runtime/package size is too high.
21. If three image slots are confirmed, use slot 1 as champion/current safe package.
22. Use slot 2 as high-resolution H+ or 7B measured candidate if it passes gates.
23. Use slot 3 as heterogeneous fusion candidate with rollback ready.
24. Start human image vertical only after general image operation is stable.
25. Start video after image weekly loop is stable.
26. Start audio after image and video no longer consume all bandwidth.
27. Keep advanced branches out of champion slot until proven.
28. Stop expansion if Brier, runtime, package size, or rollback safety worsens.
29. Do not make `1024/1152`, mixed-size inference, multiview, C-RADIOv4-H, or 7B a default unless fresh calibration, parity, GASBench timing, and rollback all pass.

Expansion gate:

```text
No benchmark evidence, no expansion.
No sandbox proof, no expansion.
No rollback path, no expansion.
No calibration win, no push.
```

## Direct-DINO Build Order
Use this if skipping tiny CNN.

1. Complete Step 1.
2. Complete Step 2.
3. Build Step 4 import validator.
4. Build Step 4 offline package test.
5. Build Step 3 DINO smoke package.
6. Run GASBench debug on DINO smoke package.
7. Build Step 5 manifests.
8. Build Step 6 metrics.
9. Train Step 7 frozen DINOv3 baseline.
10. Build Step 9 calibrator.
11. Run Step 10 small and gasstation-only.
12. Start Step 8 full fine-tune or LoRA only after all previous gates pass.

## Source Notes
Official DINOv3 Transformers docs confirm DINOv3 support through `AutoImageProcessor`, `AutoModel`, DINOv3 ViT classes, DINOv3 ConvNeXt classes, CLS/register/patch token usage, and bf16 examples.
Official MetaCLIP2 Transformers docs confirm `MetaClip2Model` and `MetaClip2VisionModel`, and state MetaCLIP2 usage uses MetaCLIP2 classes instead of `CLIPModel`.
Official PEFT LoRA docs confirm `merge_and_unload()` merges adapters into standalone model weights.
Official Safetensors docs confirm safe tensor loading and saving through `safe_open`, `save_file`, and torch helpers.
Official HF Datasets docs confirm streaming works through `load_dataset(..., streaming=True)` for large dataset inspection.
Official Hugging Face Hub docs confirm `snapshot_download()` for local immutable repository snapshots.
Official PyTorch AMP docs confirm autocast lower precision behavior.
Official scikit-learn calibration docs confirm probability calibration and Brier-based evaluation.
