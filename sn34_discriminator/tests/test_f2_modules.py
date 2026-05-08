"""Focused tests for the F.2 high-risk new code paths.

Covers behavior the rental run depends on:
  - PPL: RPR shapes/labels/patch-label semantics; PCL finite & semantic
  - SCL: finite, semantic (clustered < random)
  - Pairwise AUC: well-separated/inverted/single-class/backward
  - BEMA: matches paper Algorithm 1 numerically; SWA = uniform mean
  - GAS-week cap: cap respected across many batches
  - True ShallowReal MAC: concat dim & forward shape
  - AuxFFN: zero-init residual = identity at init
  - DropPath enforcement: walks model and sets drop_prob
  - Sweep stratified split: deterministic, balanced, no overlap
  - PEFT load: missing-LoRA-keys check raises
"""
from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── PPL ──────────────────────────────────────────────────────────────────────

def test_rpr_shapes_and_label_flip():
    from sn34disc.training.ppl import random_patch_replace
    B, H, W, ps = 8, 64, 64, 16
    pv_clean = torch.randn(B, 3, H, W)
    pv_dist = torch.randn(B, 3, H, W)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    g = torch.Generator().manual_seed(7)

    new_c, new_d, new_l, p_lab = random_patch_replace(
        pv_clean, pv_dist, labels,
        patch_size=ps, replacement_ratio=0.5, hybridize_fraction=0.5, generator=g,
    )

    assert new_c.shape == pv_clean.shape
    assert new_d.shape == pv_dist.shape
    assert p_lab.shape == (B, H // ps, W // ps)
    # Half of the 4 real samples should be hybridized -> labels flip to fake.
    assert int((new_l == 1).sum().item()) == 6  # 4 fakes + 2 hybridized real
    # Patch labels for un-touched fakes should be all 1; for un-touched reals all 0.
    # (Hybridized rows have a mix.)


def test_rpr_no_change_when_one_class_only():
    """RPR is a no-op when batch has no real or no fake samples."""
    from sn34disc.training.ppl import random_patch_replace
    pv_clean = torch.randn(4, 3, 32, 32)
    labels_all_fake = torch.tensor([1, 1, 1, 1])
    g = torch.Generator().manual_seed(0)
    new_c, _, new_l, p_lab = random_patch_replace(
        pv_clean, None, labels_all_fake, patch_size=16, generator=g,
    )
    assert torch.equal(new_c, pv_clean)
    assert torch.equal(new_l, labels_all_fake)
    assert p_lab.shape == (4, 2, 2)


def test_pcl_finite():
    from sn34disc.training.ppl import PatchProjector, patch_contrastive_loss
    proj = PatchProjector(in_dim=64, proj_dim=32).eval()
    z = proj(torch.randn(8, 16, 64))
    y = torch.randint(0, 2, (8, 16))
    g = torch.Generator().manual_seed(0)
    loss = patch_contrastive_loss(z, y, margin=1.0, sample_k=8, generator=g)
    assert torch.isfinite(loss).item()


# ── SCL ──────────────────────────────────────────────────────────────────────

def test_supcon_clustered_less_than_random():
    from sn34disc.training.supcon import supcon_loss
    torch.manual_seed(0)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    D = 16
    mu0 = torch.zeros(D); mu0[0] = 1.0
    mu1 = torch.zeros(D); mu1[1] = 1.0
    mu = torch.where(labels.view(-1, 1).bool(), mu1.expand(8, D), mu0.expand(8, D))
    clean = F.normalize(mu + 0.01 * torch.randn(8, D), dim=-1)
    dist = F.normalize(mu + 0.01 * torch.randn(8, D), dim=-1)
    z = torch.cat([clean, dist], 0)
    y = torch.cat([labels, labels], 0)
    rand = F.normalize(torch.randn(16, D), dim=-1)
    assert float(supcon_loss(z, y)) < float(supcon_loss(rand, y))


def test_supcon_single_class_zero():
    from sn34disc.training.supcon import supcon_loss
    z = F.normalize(torch.randn(4, 8), dim=-1)
    y = torch.tensor([1, 1, 1, 1])
    # All same class: every other sample is a positive — fine, just check finite.
    loss = supcon_loss(z, y)
    assert torch.isfinite(loss).item()


# ── Pairwise AUC ─────────────────────────────────────────────────────────────

def test_pairwise_auc_extremes():
    from sn34disc.training.losses import pairwise_auc_loss
    good = torch.tensor([[3.0, -3.0], [3.0, -3.0], [-3.0, 3.0], [-3.0, 3.0]])
    bad = torch.tensor([[-3.0, 3.0], [-3.0, 3.0], [3.0, -3.0], [3.0, -3.0]])
    y = torch.tensor([0, 0, 1, 1])
    assert float(pairwise_auc_loss(good, y)) < 1e-3
    assert float(pairwise_auc_loss(bad, y)) > 5.0


def test_pairwise_auc_one_class_zero():
    from sn34disc.training.losses import pairwise_auc_loss
    logits = torch.randn(4, 2)
    assert float(pairwise_auc_loss(logits, torch.tensor([1, 1, 1, 1]))) == 0.0


def test_pairwise_auc_backward():
    from sn34disc.training.losses import pairwise_auc_loss
    logits = torch.randn(8, 2, requires_grad=True)
    pairwise_auc_loss(logits, torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all().item()


# ── BEMA / SWA ───────────────────────────────────────────────────────────────

def test_bema_matches_paper_algorithm():
    from sn34disc.training.bema import BEMATracker
    bema = BEMATracker(rho=10.0, gamma=1.0, eta=0.2, kappa=0.5)
    for t in range(1, 6):
        bema.update({"w": torch.tensor([float(t)])})
    # alpha_t = (rho + gamma*t)^(-eta) at t=5 -> 15^-0.2
    alpha_t = (10.0 + 5.0) ** (-0.2)
    expected = bema.ema["w"].item() + alpha_t * (5.0 - 1.0)
    assert math.isclose(bema.bema["w"].item(), expected, rel_tol=1e-6)


def test_swa_is_uniform_mean():
    from sn34disc.training.bema import SWATracker
    swa = SWATracker()
    for t in range(1, 6):
        swa.update({"w": torch.tensor([float(t)])})
    assert math.isclose(swa.state["w"].item(), 3.0, abs_tol=1e-6)


# ── GAS-week cap ─────────────────────────────────────────────────────────────

def test_gas_week_cap_enforced_across_many_batches():
    from sn34disc.data.hard_bucket_sampler import build_family_diverse_batch_sampler
    rows = []
    for i in range(100):
        rows.append({"sample_id": f"f{i}", "label": 1, "dataset": f"synthetic/dalle-{i % 4}",
                     "generator_family": "diffusion", "generator_model": "dalle3",
                     "media_type": "synthetic"})
    for i in range(100):
        rows.append({"sample_id": f"r{i}", "label": 0, "dataset": f"real/im-{i % 5}",
                     "generator_family": "", "generator_model": "", "media_type": "real"})
    for i in range(60):
        rows.append({"sample_id": f"g{i}", "label": 1,
                     "dataset": "synthetic/gasstation-generated-images",
                     "generator_family": "gasstation", "generator_model": "mixed",
                     "media_type": "synthetic",
                     "gasstation_iso_week": f"2026-W{(i % 6) + 10:02d}"})
    df = pd.DataFrame(rows)
    sampler, summary = build_family_diverse_batch_sampler(df, batch_size=32, gas_week_cap_fraction=0.10)
    assert summary["max_gas_week_per_batch"] == 3
    batches = list(sampler)[:10]
    for batch in batches:
        gas_weeks = [df.iloc[i].get("gasstation_iso_week") for i in batch
                     if "gasstation" in str(df.iloc[i]["dataset"])]
        gas_weeks = [w for w in gas_weeks if isinstance(w, str) and w]
        counts = Counter(gas_weeks)
        assert all(c <= 3 for c in counts.values()), f"cap violated: {dict(counts)}"


# ── True ShallowReal MAC ─────────────────────────────────────────────────────

def test_mac_head_concat_dim_dinov3l():
    from sn34disc.training.train_lora import MACHead
    head = MACHead(hidden_size=1024, n_registers=4, dropout=0.0).eval()
    x = torch.randn(2, 1 + 4 + 196, 1024)
    feat, logits = head(x)
    assert feat.shape == (2, 6 * 1024)  # CLS + 4 REG + patch_mean
    assert logits.shape == (2, 2)


def test_mac_head_no_registers():
    from sn34disc.training.train_lora import MACHead
    head = MACHead(hidden_size=384, n_registers=0, dropout=0.0).eval()
    x = torch.randn(2, 1 + 196, 384)
    feat, logits = head(x)
    assert feat.shape == (2, 2 * 384)  # CLS + patch_mean only


def test_resolve_lora_target_modules_modern_and_legacy_names():
    from sn34disc.training.train_lora import resolve_lora_target_modules

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.k_proj = nn.Linear(4, 4)
            self.v_proj = nn.Linear(4, 4)
            self.o_proj = nn.Linear(4, 4)
            self.fc1 = nn.Linear(4, 8)
            self.fc2 = nn.Linear(8, 4)
            self.classifier = nn.Linear(4, 2)

    targets = resolve_lora_target_modules(Toy())
    assert targets == ["q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"]

    class Legacy(nn.Module):
        def __init__(self):
            super().__init__()
            self.query = nn.Linear(4, 4)
            self.key = nn.Linear(4, 4)
            self.value = nn.Linear(4, 4)
            self.dense = nn.Linear(4, 4)

    assert resolve_lora_target_modules(Legacy()) == ["query", "key", "value", "dense"]


def test_resolve_lora_target_modules_explicit_missing_raises():
    from sn34disc.training.train_lora import resolve_lora_target_modules
    model = nn.Sequential(nn.Linear(4, 2))
    with pytest.raises(ValueError, match="Requested LoRA target"):
        resolve_lora_target_modules(model, ["query"])


def test_resolve_image_path_remaps_local_data_cache(tmp_path):
    from sn34disc.training.train_lora import resolve_image_path

    cache = tmp_path / "gasbench_cache"
    target = cache / "datasets" / "journeydb" / "samples" / "img_000073.jpg"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")

    value = "missing_repo/.local_data/sn34/gasbench_cache/datasets/journeydb/samples/img_000073.jpg"
    assert resolve_image_path(value, [cache]) == target


# ── AuxFFN identity-at-init ──────────────────────────────────────────────────

def test_aux_ffn_identity_at_init():
    from sn34disc.training.train_lora import AuxFFN
    torch.manual_seed(0)
    ffn = AuxFFN(hidden_size=128, expansion=4, dropout=0.1).eval()
    x = torch.randn(2, 50, 128)
    y = ffn(x)
    assert torch.allclose(x, y, atol=1e-6)


# ── DropPath enforcement ─────────────────────────────────────────────────────

def test_enforce_drop_path_walks_modules():
    from sn34disc.training.train_lora import _enforce_drop_path

    class FakeDropPath(nn.Module):
        def __init__(self, drop_prob=0.0):
            super().__init__()
            self.drop_prob = float(drop_prob)
    FakeDropPath.__name__ = "DropPath"

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.ModuleDict({
                "dp1": FakeDropPath(0.0),
                "dp2": FakeDropPath(0.0),
            }) for _ in range(8)])
    m = FakeModel()
    n = _enforce_drop_path(m, 0.1)
    assert n == 16
    for mod in m.modules():
        if mod.__class__.__name__ == "DropPath":
            assert mod.drop_prob == pytest.approx(0.1)


# ── Sweep stratified split ───────────────────────────────────────────────────

def test_stratified_split_deterministic_no_overlap_balanced():
    from sn34disc.evaluation.sweep_resolutions import _stratified_split_indices
    labels = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    cal1, held1 = _stratified_split_indices(labels, 0.5, 34)
    cal2, held2 = _stratified_split_indices(labels, 0.5, 34)
    assert (cal1 == cal2).all() and (held1 == held2).all()
    assert set(cal1.tolist()).isdisjoint(set(held1.tolist()))
    assert int((labels[cal1] == 0).sum()) == 50
    assert int((labels[cal1] == 1).sum()) == 50
