import math

import pytest
import torch

from sn34disc.models.dinov3_binary import HEAD_MODES, PatchAwareBinaryHead


@pytest.mark.parametrize("mode", ["mean_patch", "mac", "attn_pool", "mil_topk"])
def test_patch_aware_head_modes_return_finite_logits(mode: str) -> None:
    torch.manual_seed(34)
    head = PatchAwareBinaryHead(hidden_size=32, mode=mode, dropout=0.0)
    cls_token = torch.randn(4, 32)
    register_tokens = torch.randn(4, 4, 32)
    patch_tokens = torch.randn(4, 196, 32)

    logits = head(cls_token, register_tokens, patch_tokens)

    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()


def test_head_modes_list_matches_c2_plan() -> None:
    assert HEAD_MODES == ("cls", "mean_patch", "mac", "attn_pool", "mil_topk")


@pytest.mark.parametrize("resolution", [224, 288, 384, 448, 512])
def test_mil_topk_formula_for_vit16_resolutions(resolution: int) -> None:
    head = PatchAwareBinaryHead(hidden_size=32, mode="mil_topk", topk_fraction=0.10, min_topk=8)
    num_patches = (resolution // 16) ** 2
    expected = min(num_patches, max(8, math.ceil(0.10 * num_patches)))

    assert head.compute_topk_count(num_patches) == expected


def test_mil_topk_caps_k_to_available_patch_count() -> None:
    head = PatchAwareBinaryHead(hidden_size=32, mode="mil_topk", topk_fraction=0.10, min_topk=8)

    assert head.compute_topk_count(4) == 4
