# Offline DINO Package Runbook

Purpose: build a BitMind/GASBench-compatible DINO package that does not need Hugging Face network access at inference time.

The submitted package must contain:

- `model_config.yaml`
- `model.py`
- `config.json`
- `preprocessor_config.json`
- `backbone.safetensors`
- `head.safetensors`

The package must not import:

- `peft`
- `os`
- `sys`
- `requests`
- `socket`
- `pickle`
- `multiprocessing`
- `eval`
- `exec`

The package may import:

- `torch`
- `torch.nn`
- `torch.nn.functional`
- `pathlib`
- `safetensors.torch`
- `transformers`

## Build Command

```bash
PYTHONPATH=sn34_discriminator/src python3 -m sn34disc.packaging.export_dinov3_frozen_package \
  --model-name facebook/dinov3-vitb16-pretrain-lvd1689m \
  --head sn34_discriminator/runs/experiments/frozen_probe_dinov3_b_clean/frozen_probe_head.safetensors \
  --output-dir sn34_discriminator/packages/image_detector_dinov3_b_frozen_probe \
  --report sn34_discriminator/artifacts/reports/image_detector_dinov3_b_frozen_probe_export.json
```

## Preflight Command

Start with small offline checks because the DINO backbone is much heavier than the smoke model.

```bash
PYTHONPATH=sn34_discriminator/src python3 -m sn34disc.packaging.validate_imports \
  sn34_discriminator/packages/image_detector_dinov3_b_frozen_probe/model.py \
  --report sn34_discriminator/artifacts/reports/image_detector_dinov3_b_frozen_probe_imports.json
```

```bash
PYTHONPATH=sn34_discriminator/src python3 -m sn34disc.packaging.test_offline_package \
  sn34_discriminator/packages/image_detector_dinov3_b_frozen_probe \
  --batch-sizes 1 \
  --dtypes fp32 \
  --golden-report sn34_discriminator/packages/image_detector_dinov3_b_frozen_probe/golden_logits.json \
  --update-golden \
  --report sn34_discriminator/artifacts/reports/image_detector_dinov3_b_frozen_probe_offline.json
```

Then run full preflight only if the small check is stable.

## Critical Rule

Do not use a DINO package that tries to download weights during `load_model`.

The offline test blocks sockets and uses an empty Hugging Face cache. If the package passes, the model is not relying on network downloads.

## Current Status

This path is required before any serious push decision.

The proof DINO model can be exported for local testing, but it is not push-ready until candidate data breadth passes the synthetic coverage gate.
