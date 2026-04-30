from collections import Counter
from pathlib import Path

import pandas as pd

from sn34disc.data.hard_bucket_sampler import build_family_diverse_batch_sampler


def _fake_manifest(rows: int = 160) -> pd.DataFrame:
    records = []
    for idx in range(rows):
        label = idx % 2
        family = f"gen_{idx % 12}" if label == 1 else None
        dataset = f"dataset_{idx % 10}"
        records.append(
            {
                "sample_id": f"s{idx}",
                "label": label,
                "dataset": dataset,
                "media_type": "semisynthetic" if idx % 17 == 0 else ("synthetic" if label else "real"),
                "generator_family": family,
                "generator_model": family,
            }
        )
    return pd.DataFrame(records)


def test_family_diverse_sampler_respects_batch_caps() -> None:
    df = _fake_manifest()
    sampler, summary = build_family_diverse_batch_sampler(df, batch_size=20, seed=34, family_cap_fraction=0.25, dataset_cap_fraction=0.30)
    records_by_index = {
        int(row["index"]): row
        for row in sampler.records
    }

    for batch_idx, batch in zip(range(20), sampler):
        families = Counter(str(records_by_index[i]["family"]) for i in batch)
        datasets = Counter(str(records_by_index[i]["dataset"]) for i in batch)
        assert max(families.values()) <= 5, batch_idx
        assert max(datasets.values()) <= 6, batch_idx

    assert summary["families"] >= 10
    assert summary["datasets"] == 10


def test_family_diverse_sampler_upweights_failure_rows(tmp_path: Path) -> None:
    df = _fake_manifest()
    failures = pd.DataFrame(
        [
            {"sample_id": "s3", "failure_type": "false_negative_synthetic", "media_type": "synthetic"},
            {"sample_id": "s17", "failure_type": "false_negative_synthetic", "media_type": "semisynthetic"},
        ]
    )
    failures_path = tmp_path / "failures.parquet"
    failures.to_parquet(failures_path)

    _, summary = build_family_diverse_batch_sampler(df, batch_size=20, seed=34, failures_parquet=failures_path)

    assert summary["weighted_rows"] >= 2
    assert summary["hard_weight_max"] >= 2.5
