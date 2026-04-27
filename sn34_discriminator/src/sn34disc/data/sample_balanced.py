from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .common import read_table, write_json, write_parquet


def sample_manifest(
    df: pd.DataFrame,
    max_rows: int,
    dataset_cap_fraction: float = 0.15,
    seed: int = 34,
    label_column: str = "label",
    generator_column: str = "generator_model",
    gas_week_column: str = "gasstation_week",
    target_gas_fraction: float | None = None,
) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if label_column in df.columns:
        per_label = max(1, max_rows // int(df[label_column].nunique()))
        parts = []
        for _, group in df.groupby(label_column):
            parts.append(group.sample(n=min(len(group), per_label), random_state=seed))
        sampled = pd.concat(parts, ignore_index=True)
    else:
        sampled = pd.DataFrame()
    per_dataset_cap = max(1, int(max_rows * dataset_cap_fraction))
    dataset_col = "dataset" if "dataset" in df.columns else "dataset_name" if "dataset_name" in df.columns else None
    if dataset_col:
        capped_parts: list[pd.DataFrame] = []
        source = sampled if len(sampled) else df
        for _, group in source.groupby(dataset_col):
            capped_parts.append(group.sample(n=min(len(group), per_dataset_cap), random_state=seed))
        sampled = pd.concat(capped_parts, ignore_index=True)
    if generator_column in df.columns and len(sampled) < max_rows:
        gen_source = df.drop(sampled.index, errors="ignore")
        for _, group in gen_source.groupby(generator_column):
            if len(sampled) >= max_rows:
                break
            take = min(len(group), max(1, max_rows // max(1, int(df[generator_column].nunique()))))
            sampled = pd.concat([sampled, group.sample(n=take, random_state=seed)], ignore_index=True)
    if target_gas_fraction is not None and gas_week_column in df.columns:
        target_gas_rows = int(max_rows * target_gas_fraction)
        gas_rows = sampled[gas_week_column].notna().sum() if gas_week_column in sampled else 0
        if gas_rows < target_gas_rows:
            gas_source = df[df[gas_week_column].notna()].drop(sampled.index, errors="ignore")
            need = min(target_gas_rows - int(gas_rows), len(gas_source))
            if need > 0:
                sampled = pd.concat([sampled, gas_source.sample(n=need, random_state=seed)], ignore_index=True)
    if len(sampled) < max_rows:
        rest = df.drop(sampled.index, errors="ignore")
        need = min(max_rows - len(sampled), len(rest))
        if need > 0:
            sampled = pd.concat([sampled, rest.sample(n=need, random_state=seed)], ignore_index=True)
    return sampled.sample(n=min(max_rows, len(sampled)), random_state=seed).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a balanced sample manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--max-rows", type=int, default=10000)
    parser.add_argument("--dataset-cap-fraction", type=float, default=0.15)
    parser.add_argument("--target-gas-fraction", type=float, default=None)
    parser.add_argument("--output", type=Path, default=Path("sn34_discriminator/artifacts/manifests/tier0_gasstation_images_sample.parquet"))
    parser.add_argument("--summary", type=Path, default=Path("sn34_discriminator/artifacts/reports/tier0_gasstation_images_sample.json"))
    args = parser.parse_args()
    df = read_table(args.manifest)
    sample = sample_manifest(df, args.max_rows, args.dataset_cap_fraction, target_gas_fraction=args.target_gas_fraction)
    write_parquet(sample, args.output)
    summary = {
        "status": "pass",
        "input_rows": int(len(df)),
        "sample_rows": int(len(sample)),
        "output": str(args.output),
        "by_label": sample.groupby("label").size().to_dict() if "label" in sample else {},
        "by_dataset": sample.groupby("dataset").size().to_dict() if "dataset" in sample else {},
        "by_generator_model": sample.groupby("generator_model").size().to_dict() if "generator_model" in sample else {},
        "by_gasstation_week": sample.groupby("gasstation_week").size().to_dict() if "gasstation_week" in sample else {},
        "dataset_cap_fraction": args.dataset_cap_fraction,
        "target_gas_fraction": args.target_gas_fraction,
    }
    write_json(args.summary, summary)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
