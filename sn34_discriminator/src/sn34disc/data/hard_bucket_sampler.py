from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd
import torch
from torch.utils.data import Sampler


FAILURE_TYPE_WEIGHTS = {
    "false_negative_synthetic": 2.5,
    "false_positive_real": 1.8,
    "semisynthetic_failure": 2.2,
}


@dataclass(frozen=True)
class SamplerSummary:
    rows: int
    weighted_rows: int
    families: int
    datasets: int
    family_cap_fraction: float
    dataset_cap_fraction: float
    max_family_per_batch: int
    max_dataset_per_batch: int
    hard_weight_mean: float
    hard_weight_max: float
    gas_rows: int
    gas_iso_weeks: int
    gas_week_cap_fraction: float
    max_gas_week_per_batch: int


def _safe_bucket(value: object, fallback: str = "unknown") -> str:
    if value is None or pd.isna(value):
        return fallback
    text = str(value)
    return text if text and text not in {"None", "nan", "NaT"} else fallback


def load_failure_weights(failures_parquet: Path | None) -> dict[str, float]:
    if failures_parquet is None or not failures_parquet.exists():
        return {}
    failures = pd.read_parquet(failures_parquet)
    if "sample_id" not in failures.columns:
        return {}
    weights: dict[str, float] = {}
    for row in failures.to_dict(orient="records"):
        sample_id = _safe_bucket(row.get("sample_id"))
        failure_type = _safe_bucket(row.get("failure_type"))
        media_type = _safe_bucket(row.get("media_type"))
        weight = FAILURE_TYPE_WEIGHTS.get(failure_type, 2.0)
        if media_type == "semisynthetic":
            weight = max(weight, FAILURE_TYPE_WEIGHTS["semisynthetic_failure"])
        weights[sample_id] = max(weights.get(sample_id, 1.0), weight)
    return weights


_GAS_DATASET_TOKEN = "gasstation"


def _is_gasstation(dataset: str) -> bool:
    return _GAS_DATASET_TOKEN in dataset.lower()


def _resolve_gas_week(row: dict[str, object] | pd.Series, dataset: str) -> str:
    """Return the GAS-Station ISO week bucket key, or '' for non-GAS rows."""
    if not _is_gasstation(dataset):
        return ""
    iso_week = _safe_bucket(row.get("gasstation_iso_week"), fallback="")
    if iso_week:
        return iso_week
    # Fall back across the column names used by GASBench and our manifests.
    for fallback_col in (
        "gasstation_week",
        "upload_iso_week",
        "generated_iso_week",
        "iso_week",
    ):
        v = _safe_bucket(row.get(fallback_col), fallback="")
        if v:
            return v
    return "gas::unknown_week"


def build_sampler_records(df: pd.DataFrame, failure_weights: dict[str, float] | None = None) -> list[dict[str, object]]:
    failure_weights = failure_weights or {}
    records: list[dict[str, object]] = []
    for idx, row in df.reset_index(drop=True).iterrows():
        sample_id = _safe_bucket(row.get("sample_id"), fallback=str(idx))
        label = int(row.get("label", 0))
        generator_family = _safe_bucket(row.get("generator_family"), fallback="")
        dataset = _safe_bucket(row.get("dataset"), fallback="unknown_dataset")
        if generator_family:
            family = generator_family
        elif label == 0:
            family = f"real::{dataset}"
        else:
            family = _safe_bucket(row.get("generator_model"), fallback=dataset)
        media_type = _safe_bucket(row.get("media_type"))
        weight = float(failure_weights.get(sample_id, 1.0))
        if media_type == "semisynthetic":
            weight = max(weight, 1.5)
        gas_week = _resolve_gas_week(row, dataset)
        records.append(
            {
                "index": int(idx),
                "sample_id": sample_id,
                "label": label,
                "dataset": dataset,
                "family": family,
                "weight": weight,
                "gas_week": gas_week,
            }
        )
    return records


class FamilyDiverseBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        records: list[dict[str, object]],
        batch_size: int,
        seed: int = 34,
        family_cap_fraction: float = 0.25,
        dataset_cap_fraction: float = 0.30,
        gas_week_cap_fraction: float = 0.10,
        num_samples: int | None = None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not records:
            raise ValueError("records must not be empty")
        self.records = records
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.family_cap_fraction = float(family_cap_fraction)
        self.dataset_cap_fraction = float(dataset_cap_fraction)
        self.gas_week_cap_fraction = float(gas_week_cap_fraction)
        self.num_samples = int(num_samples or len(records))
        self.max_family_per_batch = max(1, math.floor(self.batch_size * self.family_cap_fraction))
        self.max_dataset_per_batch = max(1, math.floor(self.batch_size * self.dataset_cap_fraction))
        self.max_gas_week_per_batch = max(1, math.floor(self.batch_size * self.gas_week_cap_fraction))

    def __len__(self) -> int:
        return math.ceil(self.num_samples / self.batch_size)

    def _draw_batch(self, generator: torch.Generator, weights: torch.Tensor) -> list[int]:
        batch: list[int] = []
        family_counts: Counter[str] = Counter()
        dataset_counts: Counter[str] = Counter()
        gas_week_counts: Counter[str] = Counter()
        attempts = 0
        max_attempts = self.batch_size * 100
        while len(batch) < self.batch_size and attempts < max_attempts:
            attempts += 1
            choice = int(torch.multinomial(weights, num_samples=1, replacement=True, generator=generator).item())
            record = self.records[choice]
            family = str(record["family"])
            dataset = str(record["dataset"])
            gas_week = str(record.get("gas_week", ""))
            if family_counts[family] >= self.max_family_per_batch:
                continue
            if dataset_counts[dataset] >= self.max_dataset_per_batch:
                continue
            if gas_week and gas_week_counts[gas_week] >= self.max_gas_week_per_batch:
                continue
            batch.append(int(record["index"]))
            family_counts[family] += 1
            dataset_counts[dataset] += 1
            if gas_week:
                gas_week_counts[gas_week] += 1
        while len(batch) < self.batch_size:
            choice = int(torch.multinomial(weights, num_samples=1, replacement=True, generator=generator).item())
            batch.append(int(self.records[choice]["index"]))
        return batch

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        weights = torch.tensor([float(record["weight"]) for record in self.records], dtype=torch.double)
        produced = 0
        while produced < self.num_samples:
            batch = self._draw_batch(generator, weights)
            remaining = self.num_samples - produced
            yield batch[:remaining]
            produced += len(batch[:remaining])


def build_family_diverse_batch_sampler(
    df: pd.DataFrame,
    batch_size: int,
    seed: int = 34,
    failures_parquet: Path | None = None,
    family_cap_fraction: float = 0.25,
    dataset_cap_fraction: float = 0.30,
    gas_week_cap_fraction: float = 0.10,
) -> tuple[FamilyDiverseBatchSampler, dict[str, object]]:
    failure_weights = load_failure_weights(failures_parquet)
    records = build_sampler_records(df, failure_weights)
    sampler = FamilyDiverseBatchSampler(
        records,
        batch_size=batch_size,
        seed=seed,
        family_cap_fraction=family_cap_fraction,
        dataset_cap_fraction=dataset_cap_fraction,
        gas_week_cap_fraction=gas_week_cap_fraction,
    )
    weights = [float(record["weight"]) for record in records]
    gas_records = [r for r in records if str(r.get("gas_week", ""))]
    gas_weeks = {str(r["gas_week"]) for r in gas_records}
    summary = SamplerSummary(
        rows=len(records),
        weighted_rows=sum(1 for value in weights if value > 1.0),
        families=len({str(record["family"]) for record in records}),
        datasets=len({str(record["dataset"]) for record in records}),
        family_cap_fraction=family_cap_fraction,
        dataset_cap_fraction=dataset_cap_fraction,
        max_family_per_batch=sampler.max_family_per_batch,
        max_dataset_per_batch=sampler.max_dataset_per_batch,
        hard_weight_mean=float(sum(weights) / max(1, len(weights))),
        hard_weight_max=float(max(weights) if weights else 0.0),
        gas_rows=len(gas_records),
        gas_iso_weeks=len(gas_weeks),
        gas_week_cap_fraction=gas_week_cap_fraction,
        max_gas_week_per_batch=sampler.max_gas_week_per_batch,
    )
    return sampler, asdict(summary)
