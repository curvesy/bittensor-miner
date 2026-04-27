# Day-0 Safetensors Spec Summary

Source: `gasbench/docs/Safetensors.md`

## Current Format
Safetensors is the current competition submission format.
ONNX is no longer accepted for current competition submissions.

## Required Files
- `model_config.yaml`
- `model.py`
- `*.safetensors`
- `config.json` is optional only when needed by offline model construction.

## Required Entry Point
`model.py` must define `load_model(weights_path: str, num_classes: int = 2) -> torch.nn.Module`.
GASBench may pass model config fields as `**kwargs`; packages should accept `**kwargs` safely.

## Image Contract
Input is uint8 `[B, 3, H, W]` RGB.
The model casts and normalizes internally.
Output is raw logits `[B, 2]`.
Class order is `[real, synthetic]`.

## Video Contract
Input is uint8 `[B, T, 3, H, W]` RGB.
The model aggregates temporally internally.
Output is raw logits `[B, 2]`.

## Audio Contract
Input is float32 `[B, 96000]`.
Output is raw logits `[B, 2]`.

