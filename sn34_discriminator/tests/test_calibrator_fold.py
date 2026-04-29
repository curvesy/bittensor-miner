from __future__ import annotations

import torch

from sn34disc.calibration.fold import fold_calibrator_into_head_state


def _head_state() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(34)
    return {
        "0.weight": torch.randn(5, generator=generator),
        "0.bias": torch.randn(5, generator=generator),
        "2.weight": torch.randn(2, 5, generator=generator),
        "2.bias": torch.randn(2, generator=generator),
    }


def test_fold_matches_project_logit_calibrator_convention() -> None:
    head = _head_state()
    calibrator = {
        "log_temperature": torch.log(torch.tensor([0.965], dtype=torch.float32)),
        "bias": torch.tensor([-0.229, 0.229], dtype=torch.float32),
    }

    folded, result = fold_calibrator_into_head_state(
        head,
        calibrator,
        convention="post_scale_bias",
    )

    x = torch.randn(32, 5, generator=torch.Generator().manual_seed(35))
    raw = x @ head["2.weight"].T + head["2.bias"]
    expected = raw / result.temperature + torch.tensor(result.bias)
    actual = x @ folded["2.weight"].float().T + folded["2.bias"].float()

    assert result.convention == "post_scale_bias"
    assert result.folded_weight_key == "2.weight"
    assert result.folded_bias_key == "2.bias"
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_fold_supports_pre_scale_bias_convention() -> None:
    head = _head_state()
    calibrator = {
        "temperature": torch.tensor([1.3], dtype=torch.float32),
        "bias": torch.tensor([0.11, -0.07], dtype=torch.float32),
    }

    folded, result = fold_calibrator_into_head_state(
        head,
        calibrator,
        convention="pre_scale_bias",
    )

    x = torch.randn(16, 5, generator=torch.Generator().manual_seed(36))
    raw = x @ head["2.weight"].T + head["2.bias"]
    expected = (raw + torch.tensor(result.bias)) / result.temperature
    actual = x @ folded["2.weight"].float().T + folded["2.bias"].float()

    assert result.convention == "pre_scale_bias"
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
