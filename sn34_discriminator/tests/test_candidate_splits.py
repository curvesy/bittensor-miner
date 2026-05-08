"""Focused tests for the 2026 win-recipe additions to build_candidate_splits.

Covers:
  - --gas-fraction oversamples GAS-Station rows up to the target fraction
  - --holdout-week reserves the freshest week as calibration-only
  - the function falls back cleanly when GAS or holdout rows are absent
  - the SN34_DATA_ROOT path resolver picks up env-var-rooted caches
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sn34disc.data.build_candidate_splits import (
    GAS_DATASET_NAME,
    GAS_WEEK_COL,
    make_candidate_splits,
)


def _row(label, dataset, sample_id, week=None, media_type=None):
    return {
        "label": label,
        "dataset": dataset,
        "sample_id": sample_id,
        "media_type": media_type or ("real" if label == 0 else "synthetic"),
        GAS_WEEK_COL: week,
        "local_path": f"/tmp/{dataset}/{sample_id}.jpg",
        "phash": f"hash_{sample_id}",
        "sha256": f"sha_{sample_id}",
        "pixel_count": 224 * 224,
    }


def _synthetic_pool() -> pd.DataFrame:
    """Build a fake pool with enough rows to satisfy 200/20/20 per-class splits."""
    rows: list[dict] = []
    # 300 real rows
    for i in range(300):
        rows.append(_row(label=0, dataset="flickr30k", sample_id=f"r_{i:04d}"))
    # 50 GAS-Station rows across 4 weeks (W15-W18)
    for i in range(50):
        rows.append(
            _row(
                label=1,
                dataset=GAS_DATASET_NAME,
                sample_id=f"g_{i:04d}",
                week=f"2026W{15 + (i % 4):02d}",
            )
        )
    # 300 non-GAS synthetic rows
    for i in range(300):
        rows.append(_row(label=1, dataset="dalle-3-1m", sample_id=f"s_{i:04d}"))
    return pd.DataFrame(rows)


def test_gas_fraction_oversamples_gasstation_to_target_share() -> None:
    df = _synthetic_pool()
    split = make_candidate_splits(
        df, train_per_class=100, val_per_class=20, cal_per_class=20, seed=34, gas_fraction=0.30
    )
    train_synth = split[(split["split"] == "train") & (split["label"] == 1)]
    train_gas = train_synth[train_synth["dataset"] == GAS_DATASET_NAME]
    actual = len(train_gas) / len(train_synth)
    # Target is 0.30; allow ±0.02 for rounding (round(100*0.3)=30 → 30/100=0.30).
    assert abs(actual - 0.30) <= 0.02, f"GAS share = {actual:.3f}, expected 0.30"


def test_holdout_week_excludes_from_train_and_seeds_calibration() -> None:
    df = _synthetic_pool()
    split = make_candidate_splits(
        df,
        train_per_class=100,
        val_per_class=20,
        cal_per_class=20,
        seed=34,
        gas_fraction=0.30,
        holdout_week="2026W18",
    )
    train_synth = split[(split["split"] == "train") & (split["label"] == 1)]
    train_w18 = train_synth[train_synth[GAS_WEEK_COL].astype(str) == "2026W18"]
    assert len(train_w18) == 0, "holdout week leaked into synthetic train split"

    cal = split[split["split"] == "calibration"]
    cal_w18 = cal[cal[GAS_WEEK_COL].astype(str) == "2026W18"]
    assert len(cal_w18) > 0, "holdout week never reached calibration"


def test_oversampling_when_gas_pool_too_small() -> None:
    """50 GAS rows total, asking for 60 in train (with 4 weeks - 1 holdout)."""
    df = _synthetic_pool()
    split = make_candidate_splits(
        df,
        train_per_class=200,
        val_per_class=20,
        cal_per_class=20,
        seed=34,
        gas_fraction=0.30,  # 60 GAS train rows needed
        holdout_week="2026W18",
    )
    train_gas = split[
        (split["split"] == "train")
        & (split["label"] == 1)
        & (split["dataset"] == GAS_DATASET_NAME)
    ]
    # We requested 60 GAS train rows from a non-holdout pool of ~37 → must have oversampled.
    assert len(train_gas) == 60, f"expected 60 GAS train rows, got {len(train_gas)}"
    # No holdout-week leakage even after oversampling.
    assert (train_gas[GAS_WEEK_COL].astype(str) != "2026W18").all()


def test_zero_gas_fraction_matches_legacy_behavior() -> None:
    df = _synthetic_pool()
    split = make_candidate_splits(
        df, train_per_class=100, val_per_class=20, cal_per_class=20, seed=34, gas_fraction=0.0
    )
    counts = split.groupby(["split", "label"]).size().to_dict()
    assert counts[("train", 0)] == 100
    assert counts[("train", 1)] == 100
    assert counts[("val", 0)] == 20
    assert counts[("val", 1)] == 20
    assert counts[("calibration", 0)] == 20
    assert counts[("calibration", 1)] == 20


def test_invalid_gas_fraction_rejected() -> None:
    df = _synthetic_pool()
    with pytest.raises(ValueError):
        make_candidate_splits(df, gas_fraction=1.5)
    with pytest.raises(ValueError):
        make_candidate_splits(df, gas_fraction=-0.1)


def test_sn34_data_root_env_var_takes_priority(monkeypatch, tmp_path: Path) -> None:
    """SN34_DATA_ROOT and SN34_DATA_ROOT/gasbench_cache must be in roots, ahead of laptop default."""
    from sn34disc.training.train_lora import default_image_path_roots

    custom_root = tmp_path / "rental_data"
    (custom_root / "gasbench_cache").mkdir(parents=True)
    monkeypatch.setenv("SN34_DATA_ROOT", str(custom_root))

    roots = default_image_path_roots()
    root_strs = [str(r) for r in roots]
    assert str(custom_root) in root_strs
    assert str(custom_root / "gasbench_cache") in root_strs
    # SN34_DATA_ROOT entries must precede the laptop default .local_data root.
    sn34_idx = root_strs.index(str(custom_root))
    laptop_default = next(
        (i for i, r in enumerate(root_strs) if r.endswith(".local_data/sn34/gasbench_cache")),
        None,
    )
    if laptop_default is not None:
        assert sn34_idx < laptop_default, "SN34_DATA_ROOT should win over laptop default"


def test_resolve_image_path_finds_file_via_sn34_data_root(monkeypatch, tmp_path: Path) -> None:
    from sn34disc.training.train_lora import resolve_image_path

    cache_dir = tmp_path / "rental" / "gasbench_cache"
    fake_dataset = cache_dir / "datasets" / "flickr30k" / "samples"
    fake_dataset.mkdir(parents=True)
    fake_file = fake_dataset / "img_test.jpg"
    fake_file.write_bytes(b"x")

    monkeypatch.setenv("SN34_DATA_ROOT", str(tmp_path / "rental"))

    # Manifest stores a path with the legacy laptop-style prefix.
    legacy_path = "sn34_discriminator/.local_data/sn34/gasbench_cache/datasets/flickr30k/samples/img_test.jpg"
    resolved = resolve_image_path(legacy_path)
    assert resolved == fake_file
