# Day-0 Environment And Contract Report

## Status
Step 1 is complete enough to create the project scaffold.
Training is blocked until the dependency and license items below are resolved.

## Environment
- Recorded at: `2026-04-26T22:35:26+04:00`
- Hostname: `sina`
- `python`: not found on PATH
- `python3`: `Python 3.13.3`
- GPU: `nvidia-smi` failed because it could not communicate with the NVIDIA driver

## Local Repos
- `bitmind-subnet` version: `4.6.1`
- `bitmind-subnet` commit: `b9c93b0f65386b57f9564c2fc7074ca9538e3b93`
- `gasbench` version: `0.6.5`
- `gasbench` commit: `d543cfffa8deaf2818f2d3b28201a35e2c3306a0`

## CLI Status
- `gascli` is not installed on PATH.
- `gasbench` is not installed on PATH.
- `python3 -m gas.cli d push --help` works from `bitmind-subnet/`.
- `python3 -m gas.cli d perf --help` works from `bitmind-subnet/`.
- `env PYTHONPATH=src python3 -m gasbench.cli run --help` fails from `gasbench/` because `decord` is missing.
- `env PYTHONPATH=src python3 -m gasbench.cli download --help` fails from `gasbench/` because `decord` is missing.

## Package Contract
- Current submission format: Safetensors ZIP.
- ONNX status: legacy and not accepted for current competition submissions.
- Required package files: `model_config.yaml`, `model.py`, `*.safetensors`.
- Required entry point: `load_model(weights_path, num_classes=2, **kwargs)`.
- Model must return a `torch.nn.Module`.
- Image input: uint8 `[B, 3, H, W]`.
- Video input: uint8 `[B, T, 3, H, W]`.
- Audio input: float32 `[B, 96000]`.
- Output: raw logits `[B, 2]`.
- Class order: `[real, synthetic]`.
- Semisynthetic maps to synthetic for binary scoring.

## Scoring
- SN34 uses MCC and Brier.
- `alpha = 1.2`.
- `beta = 1.8`.
- `MCC_norm = ((MCC + 1) / 2) ** 1.2`.
- `Brier_norm = ((0.25 - Brier) / 0.25) ** 1.8`, clamped at zero.
- `sn34_score = sqrt(MCC_norm * Brier_norm)`.
- Calibration is mandatory because Brier has high scoring leverage.

## Push Contract
- Push command: `gascli d push`.
- Image flag: `--image-model`.
- Video flag: `--video-model`.
- Audio flag: `--audio-model`.
- Vertical flag: `--vertical general|human`.
- Human vertical rejects audio.
- Default mainnet netuid: `34`.
- Live upload response can include `submissions_used` and `submissions_max`.
- Do not re-implement presigned URLs, R2 upload, Epistula signing, or blockchain registration.

## Benchmark Contract
- Entrance exam mode: `gasbench run --small`.
- Entrance threshold: `80%` average accuracy.
- Entrance timeout: `5100` seconds.
- Full timeout: `18000` seconds per modality.
- Local full benchmark does not include private holdouts.

## Reward Pool Scope
- `bitmind-subnet/docs/Incentive.md` confirms independent winners per modality.
- `gascli d perf` supports filtering by modality and vertical.
- Exact separate reward-pool behavior for `vertical=human` versus `vertical=general` was not proven from validator code in this pass; treat as a monitoring scope to verify from live results.

## DeeperForensics Constants
From `gasbench/src/gasbench/processing/transforms.py`:

- `CS`: `[0.4, 0.3, 0.2, 0.1, 0.0]`
- `CC`: `[0.85, 0.725, 0.6, 0.475, 0.35]`
- `BW`: `[16, 32, 48, 64, 80]`
- `GNC`: `[0.001, 0.002, 0.005, 0.01, 0.05]`
- `GB`: `[7, 9, 13, 17, 21]`
- `JPEG`: `[2, 3, 4, 5, 6]`

## DINOv3 License Status
Not verified in this environment.
Before DINO training, verify and accept gated licenses for:

- `facebook/dinov3-vitb16-pretrain-lvd1689m`
- `facebook/dinov3-vitl16-pretrain-lvd1689m`
- `facebook/dinov3-vith16plus-pretrain-lvd1689m`
- `facebook/dinov3-vit7b16-pretrain-lvd1689m`
- DINOv3 ConvNeXt tiny, small, and base checkpoints

## Data Root Status
Planned data root `/data/sn34` could not be created due permission/read-only filesystem.
Local fallback created under `sn34_discriminator/.local_data/sn34`.
Use `/data/sn34` for real training on the target machine if writable.

## Step 1 Gate
Scaffold can proceed.
DINO training cannot proceed until:

- GASBench dependencies are installed.
- DINOv3 license acceptance is verified.
- GPU availability is confirmed or a rental target is selected.
- `/data/sn34` or an intentional persistent data root is available.

