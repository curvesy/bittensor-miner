from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
from safetensors.torch import load_file, save_file


@dataclass(frozen=True)
class FoldResult:
    temperature: float
    bias: list[float]
    convention: str
    folded_weight_key: str
    folded_bias_key: str
    max_abs_diff: float


def _as_scalar_temperature(calibrator_state: Mapping[str, torch.Tensor]) -> torch.Tensor:
    if "temperature" in calibrator_state:
        temperature = calibrator_state["temperature"].detach().float().reshape(())
    elif "log_temperature" in calibrator_state:
        temperature = calibrator_state["log_temperature"].detach().float().reshape(()).exp()
    else:
        raise KeyError("calibrator state must contain 'temperature' or 'log_temperature'")
    if not torch.isfinite(temperature) or float(temperature.item()) <= 0.0:
        raise ValueError(f"invalid calibrator temperature: {float(temperature.item())}")
    return temperature


def _as_bias(calibrator_state: Mapping[str, torch.Tensor], num_classes: int) -> torch.Tensor:
    bias = calibrator_state.get("bias")
    if bias is None:
        return torch.zeros(num_classes, dtype=torch.float32)
    bias = bias.detach().float().reshape(-1)
    if bias.numel() != num_classes:
        raise ValueError(f"calibrator bias has {bias.numel()} values, expected {num_classes}")
    if not torch.isfinite(bias).all():
        raise ValueError("calibrator bias contains non-finite values")
    return bias


def _final_linear_keys(head_state: Mapping[str, torch.Tensor]) -> tuple[str, str]:
    candidates: list[tuple[int, str, str]] = []
    for key, value in head_state.items():
        if not key.endswith(".weight") or value.ndim != 2:
            continue
        prefix = key.removesuffix(".weight")
        bias_key = f"{prefix}.bias"
        bias = head_state.get(bias_key)
        if bias is None or bias.ndim != 1:
            continue
        candidates.append((int(value.shape[0]), key, bias_key))
    if not candidates:
        raise KeyError("could not find a Linear weight/bias pair in head state")
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[-1][1], candidates[-1][2]


def fold_calibrator_into_head_state(
    head_state: Mapping[str, torch.Tensor],
    calibrator_state: Mapping[str, torch.Tensor],
    *,
    convention: str = "post_scale_bias",
) -> tuple[dict[str, torch.Tensor], FoldResult]:
    """Fold a temperature+bias calibrator into the final Linear layer.

    The current project calibrator computes ``logits / T + bias``. That is the
    default ``post_scale_bias`` convention:
        W_new = W / T
        b_new = b / T + bias

    ``pre_scale_bias`` is supported for older reports that define calibration as
    ``(logits + bias) / T``:
        W_new = W / T
        b_new = (b + bias) / T
    """
    if convention not in {"post_scale_bias", "pre_scale_bias"}:
        raise ValueError(f"unsupported calibrator fold convention: {convention}")

    folded = {key: value.detach().clone() for key, value in head_state.items()}
    weight_key, bias_key = _final_linear_keys(folded)
    weight = folded[weight_key].detach().float()
    linear_bias = folded[bias_key].detach().float()
    temperature = _as_scalar_temperature(calibrator_state)
    calibrator_bias = _as_bias(calibrator_state, int(linear_bias.numel()))

    folded[weight_key] = (weight / temperature).to(dtype=head_state[weight_key].dtype)
    if convention == "post_scale_bias":
        new_bias = linear_bias / temperature + calibrator_bias
    else:
        new_bias = (linear_bias + calibrator_bias) / temperature
    folded[bias_key] = new_bias.to(dtype=head_state[bias_key].dtype)

    with torch.no_grad():
        probe = torch.randn(17, weight.shape[1], dtype=torch.float32)
        original_logits = probe @ weight.T + linear_bias
        if convention == "post_scale_bias":
            calibrated = original_logits / temperature + calibrator_bias
        else:
            calibrated = (original_logits + calibrator_bias) / temperature
        folded_logits = probe @ folded[weight_key].float().T + folded[bias_key].float()
        max_abs_diff = float((calibrated - folded_logits).abs().max().item())

    return folded, FoldResult(
        temperature=float(temperature.item()),
        bias=calibrator_bias.cpu().tolist(),
        convention=convention,
        folded_weight_key=weight_key,
        folded_bias_key=bias_key,
        max_abs_diff=max_abs_diff,
    )


def fold_calibrator_files(
    head_safetensors: Path,
    calibrator_safetensors: Path,
    output_safetensors: Path,
    *,
    convention: str = "post_scale_bias",
) -> FoldResult:
    head_state = load_file(str(head_safetensors), device="cpu")
    calibrator_state = load_file(str(calibrator_safetensors), device="cpu")
    folded, result = fold_calibrator_into_head_state(
        head_state,
        calibrator_state,
        convention=convention,
    )
    output_safetensors.parent.mkdir(parents=True, exist_ok=True)
    save_file({key: value.detach().cpu().contiguous() for key, value in folded.items()}, str(output_safetensors))
    return result
