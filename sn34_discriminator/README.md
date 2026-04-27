# SN34 BitMind Discriminator

Implementation workspace for a BitMind/GAS SN34 discriminator miner.

This project lives inside the existing repository and treats `../bitmind-subnet` and `../gasbench` as local source-of-truth reference repos.

## Current Path
The tiny CNN V0 is optional. The required first implementation proof is a package smoke path. If skipping tiny V0, build a DINO smoke package that proves:

- `model_config.yaml` exists.
- `model.py` defines `load_model(weights_path, num_classes=2, **kwargs)`.
- Weights are loaded from `*.safetensors`.
- Image input is uint8 `[B, 3, H, W]`.
- Output is raw logits `[B, 2]`.
- Import validation passes.
- Offline package loading passes.
- GASBench debug can run.

Do not start expensive DINOv3 training until package proof works.

## Local Source Of Truth
- Package format: `../gasbench/docs/Safetensors.md`
- Push behavior: `../bitmind-subnet/gas/cli.py` and `../bitmind-subnet/neurons/discriminator/push_model.py`
- Scoring: `../bitmind-subnet/docs/Incentive.md` and `../gasbench/src/gasbench/benchmarks/utils/metrics.py`
- Dataset configs: `../gasbench/src/gasbench/dataset/configs/`

## No Custom Push Logic
Use `gascli d push` for uploads. Do not re-implement presigned URLs, R2 upload, Epistula signing, or blockchain registration retries.

## Current Environment Note
Day-0 verification found that `gascli` and `gasbench` are not installed on PATH in the current shell. Local module execution works for `gas.cli` from `../bitmind-subnet`, but local `gasbench` execution currently fails because dependencies are not installed.

