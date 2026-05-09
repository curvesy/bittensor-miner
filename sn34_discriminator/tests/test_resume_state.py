from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_resume_state_roundtrip_restores_trainable_state(tmp_path: Path) -> None:
    from sn34disc.training.bema import BEMATracker, SWATracker
    from sn34disc.training.train_lora import load_resume_state, save_resume_state

    backbone = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    backbone[1].weight.requires_grad_(False)
    backbone[1].bias.requires_grad_(False)
    head = nn.Linear(4, 2)
    aux = [nn.Linear(4, 2)]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in backbone.parameters() if p.requires_grad]},
            {"params": head.parameters()},
            {"params": aux[0].parameters()},
        ],
        lr=1e-3,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)

    x = torch.randn(3, 4)
    loss = head(backbone(x)).sum() + aux[0](backbone(x)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()

    bema = BEMATracker()
    swa = SWATracker()
    snap = {"head.weight": head.weight.detach()}
    bema.update(snap)
    swa.update(snap)

    expected_head = head.weight.detach().clone()
    expected_backbone = backbone[0].weight.detach().clone()
    path = tmp_path / "resume_state.pt"
    save_resume_state(
        path,
        epoch=2,
        manifest_path=tmp_path / "manifest.parquet",
        manifest_sha256="abc123",
        backbone=backbone,
        head=head,
        aux_heads=aux,
        aux_ffn=None,
        patch_projector=None,
        scl_projector=None,
        optimizer=optimizer,
        scheduler=scheduler,
        history=[{"epoch": 1}, {"epoch": 2}],
        best_val_sn34=0.8,
        best_cal_sn34=0.7,
        best_calibrated_calibrator={"temperature": 1.0},
        ema_state={"head.weight": head.weight.detach().cpu()},
        ema_n=1,
        bema_tracker=bema,
        swa_tracker=swa,
    )

    with torch.no_grad():
        head.weight.zero_()
        backbone[0].weight.zero_()

    loaded = load_resume_state(
        path,
        device=torch.device("cpu"),
        backbone=backbone,
        head=head,
        aux_heads=aux,
        aux_ffn=None,
        patch_projector=None,
        scl_projector=None,
        optimizer=optimizer,
        scheduler=scheduler,
        bema_tracker=bema,
        swa_tracker=swa,
    )

    assert loaded["epoch_completed"] == 2
    assert torch.allclose(head.weight, expected_head)
    assert torch.allclose(backbone[0].weight, expected_backbone)
    assert loaded["best_val_sn34"] == 0.8
    assert bema.t == 1
    assert swa.n == 1
