from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .common import read_table, write_json


def _clean_weeks(values: object) -> list[str]:
    if values is None:
        return []
    return sorted({str(value) for value in values if str(value) not in {"", "None", "nan", "NaT"}})


def local_manifest_weeks(manifest_path: Path) -> list[str]:
    if not manifest_path.exists():
        return []
    df = read_table(manifest_path)
    if "gasstation_week" not in df.columns:
        return []
    gas_df = df[df.get("dataset", "").astype(str).eq("gasstation-generated-images")] if "dataset" in df.columns else df
    return _clean_weeks(gas_df["gasstation_week"].dropna().astype(str).tolist())


def cached_gasstation_week_counts(cache_dir: Path) -> dict[str, int]:
    dataset_dir = cache_dir / "datasets" / "gasstation-generated-images"
    if not dataset_dir.exists():
        return {}
    counts: dict[str, int] = {}
    for path in sorted(item for item in dataset_dir.iterdir() if item.is_dir()):
        samples = path / "samples"
        counts[path.name] = len([item for item in samples.iterdir() if item.is_file()]) if samples.exists() else 0
    return counts


def cached_gasstation_weeks(cache_dir: Path) -> list[str]:
    return sorted(week for week, count in cached_gasstation_week_counts(cache_dir).items() if count > 0)


def build_gas_delta_report(
    manifest_path: Path,
    cache_dir: Path,
    report_path: Path,
    target_weeks: int = 4,
) -> dict[str, Any]:
    local = set(local_manifest_weeks(manifest_path))
    cached_counts = cached_gasstation_week_counts(cache_dir)
    cached = {week for week, count in cached_counts.items() if count > 0}
    empty_cached = sorted(week for week, count in cached_counts.items() if count == 0)
    cached_not_indexed = sorted(cached - local)
    indexed_not_cached = sorted(local - cached)
    indexed_and_cached = sorted(local & cached)
    needs_more_weeks = len(cached | local) < target_weeks
    status = "pass" if not indexed_not_cached else "warn"
    report = {
        "status": status,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "cache_dir": str(cache_dir),
        "target_weeks": int(target_weeks),
        "local_manifest_weeks": sorted(local),
        "cached_weeks": sorted(cached),
        "cached_week_sample_counts": cached_counts,
        "empty_cached_week_dirs": empty_cached,
        "cached_not_indexed_weeks": cached_not_indexed,
        "indexed_not_cached_weeks": indexed_not_cached,
        "skipped_existing_weeks": indexed_and_cached,
        "needs_more_weeks": needs_more_weeks,
        "recommended_action": (
            "rebuild_manifest_from_cache" if cached_not_indexed else "download_more_gasstation_weeks" if needs_more_weeks or empty_cached else "none"
        ),
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Report GAS-Station week delta between local manifest and cache.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("sn34_discriminator/artifacts/manifests/block_b_cached_images_manifest_strict_deduped_size_safe.parquet"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("sn34_discriminator/.local_data/sn34/gasbench_cache"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("sn34_discriminator/artifacts/reports/b2_gas_delta_report.json"),
    )
    parser.add_argument("--target-weeks", type=int, default=4)
    args = parser.parse_args()
    report = build_gas_delta_report(args.manifest, args.cache_dir, args.report, target_weeks=args.target_weeks)
    print(
        "gas delta "
        f"{report['status']}: local={report['local_manifest_weeks']} cached={report['cached_weeks']} "
        f"cached_not_indexed={report['cached_not_indexed_weeks']} action={report['recommended_action']}"
    )
    return 0 if report["status"] in {"pass", "warn"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
