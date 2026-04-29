import torch
import torch.nn as nn

from sn34disc.training.train_frozen_probe import build_adamw_param_groups, build_warmup_cosine_scheduler


class _TinyHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.fc = nn.Linear(4, 2)


def test_adamw_param_groups_exclude_norm_and_bias_from_weight_decay() -> None:
    model = _TinyHead()
    groups = build_adamw_param_groups(model, weight_decay=0.05)
    decay_ids = {id(param) for param in groups[0]["params"]}
    no_decay_ids = {id(param) for param in groups[1]["params"]}

    assert groups[0]["weight_decay"] == 0.05
    assert groups[1]["weight_decay"] == 0.0
    assert id(model.fc.weight) in decay_ids
    assert id(model.fc.bias) in no_decay_ids
    assert id(model.norm.weight) in no_decay_ids
    assert id(model.norm.bias) in no_decay_ids


def test_warmup_cosine_scheduler_warms_then_decays() -> None:
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0)
    scheduler = build_warmup_cosine_scheduler(optimizer, total_steps=10, warmup_steps=2, min_lr_ratio=0.1)

    values = []
    for _ in range(10):
        optimizer.step()
        scheduler.step()
        values.append(scheduler.get_last_lr()[0])

    assert values[0] == 1.0
    assert values[-1] < values[2]
    assert values[-1] >= 0.1
