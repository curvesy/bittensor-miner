import torch
import torch.nn as nn
from safetensors.torch import load_file

from sn34disc.models.dinov3_binary import Dinov3BinaryClassifier, TUNING_MODES
from sn34disc.training.train_frozen_probe import save_trainable_safetensors


class _TinyDinoClassifier(Dinov3BinaryClassifier):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.model_name = "tiny"
        self.head_mode = "cls"
        self.l2_normalize_features = True
        self.backbone = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, 4),
            nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 4)),
        )
        self.head = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 2))


def test_tuning_modes_are_declared_for_c2_plan() -> None:
    assert TUNING_MODES == ("frozen", "layernorm", "frozen_with_metric_head")


def test_layernorm_tuning_unfreezes_only_backbone_norms_and_head() -> None:
    model = _TinyDinoClassifier()

    report = model.configure_tuning_mode("layernorm")
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}

    assert "backbone.0.weight" in trainable
    assert "backbone.0.bias" in trainable
    assert "backbone.2.0.weight" in trainable
    assert "backbone.2.0.bias" in trainable
    assert "backbone.1.weight" not in trainable
    assert "backbone.1.bias" not in trainable
    assert "backbone.2.1.weight" not in trainable
    assert "backbone.2.1.bias" not in trainable
    assert "head.1.weight" in trainable
    assert report["backbone_trainable_parameters"] == 16
    assert report["head_trainable_parameters"] == 18


def test_frozen_tuning_freezes_backbone_but_keeps_head_trainable() -> None:
    model = _TinyDinoClassifier()

    report = model.configure_tuning_mode("frozen")

    assert all(not param.requires_grad for param in model.backbone.parameters())
    assert all(param.requires_grad for param in model.head.parameters())
    assert report["backbone_trainable_parameters"] == 0
    assert report["head_trainable_parameters"] == 18


def test_save_trainable_safetensors_contains_layernorm_deltas_and_head(tmp_path) -> None:
    model = _TinyDinoClassifier()
    model.configure_tuning_mode("layernorm")
    output = tmp_path / "trainable.safetensors"

    save_trainable_safetensors(model, output)
    state = load_file(str(output))

    assert "backbone.0.weight" in state
    assert "backbone.1.weight" not in state
    assert "head.1.weight" in state
