from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .common import read_table, write_json


AUDIT_COLUMNS = [
    "dataset_id",
    "hf_path",
    "modality",
    "vertical",
    "media_type",
    "expected_rows",
    "actual_rows",
    "status",
    "failure_reason",
    "failure_detail",
    "checked_at",
    "resolved",
    "notes",
]


def _cached_dataset_names(cache_dir: Path) -> set[str]:
    datasets_dir = cache_dir / "datasets"
    if not datasets_dir.exists():
        return set()
    return {path.name for path in datasets_dir.iterdir() if path.is_dir()}


def _expected_rows(expected_path: Path | None, modality: str) -> list[dict[str, Any]]:
    if expected_path is None or not expected_path.exists():
        return []
    df = read_table(expected_path)
    if "modality" in df.columns:
        df = df[df["modality"].astype(str).eq(modality)].copy()
    rows = []
    for row in df.to_dict(orient="records"):
        rows.append(
            {
                "dataset_id": str(row.get("dataset", "")),
                "hf_path": "" if row.get("hf_path") is None else str(row.get("hf_path")),
                "modality": "" if row.get("modality") is None else str(row.get("modality")),
                "vertical": "" if row.get("vertical") is None else str(row.get("vertical")),
                "media_type": "" if row.get("media_type") is None else str(row.get("media_type")),
                "expected_rows": row.get("benchmark_size", ""),
            }
        )
    return rows


def build_dataset_audit(
    manifest_path: Path,
    output_csv: Path,
    report_path: Path,
    cache_dir: Path,
    expected_path: Path | None = None,
    modality: str = "image",
) -> dict[str, Any]:
    manifest = read_table(manifest_path)
    manifest_counts = manifest.groupby("dataset").size().to_dict() if "dataset" in manifest.columns else {}
    cached_names = _cached_dataset_names(cache_dir)
    expected = _expected_rows(expected_path, modality)
    if not expected:
        expected = [{"dataset_id": name, "hf_path": "", "modality": modality, "vertical": "", "media_type": "", "expected_rows": ""} for name in sorted(cached_names | set(manifest_counts))]

    checked_at = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []
    expected_names = {row["dataset_id"] for row in expected}
    for row in sorted(expected, key=lambda item: item["dataset_id"]):
        dataset_id = row["dataset_id"]
        actual_rows = int(manifest_counts.get(dataset_id, 0))
        cached = dataset_id in cached_names
        status = "pass" if actual_rows > 0 else "fail"
        if actual_rows > 0:
            reason = ""
            detail = ""
            resolved = "yes"
        elif cached:
            reason = "zero_rows_after_filtering_or_manifest_build"
            detail = "Dataset exists in cache but produced zero rows in the selected manifest."
            resolved = "no"
        else:
            reason = "not_cached_or_not_downloaded"
            detail = "Dataset is expected by config/audit but is absent from local cache."
            resolved = "no"
        records.append(
            {
                **row,
                "actual_rows": actual_rows,
                "status": status,
                "failure_reason": reason,
                "failure_detail": detail,
                "checked_at": checked_at,
                "resolved": resolved,
                "notes": "cached" if cached else "",
            }
        )

    for dataset_id in sorted((cached_names | set(manifest_counts)) - expected_names):
        actual_rows = int(manifest_counts.get(dataset_id, 0))
        records.append(
            {
                "dataset_id": dataset_id,
                "hf_path": "",
                "modality": modality,
                "vertical": "",
                "media_type": "",
                "expected_rows": "",
                "actual_rows": actual_rows,
                "status": "pass" if actual_rows > 0 else "fail",
                "failure_reason": "" if actual_rows > 0 else "cached_zero_rows",
                "failure_detail": "" if actual_rows > 0 else "Dataset exists in cache but has no usable manifest rows.",
                "checked_at": checked_at,
                "resolved": "yes" if actual_rows > 0 else "no",
                "notes": "cache_only_dataset",
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    unresolved = [row for row in records if row["status"] != "pass"]
    report = {
        "status": "pass" if not unresolved else "warn",
        "manifest_path": str(manifest_path),
        "expected_path": None if expected_path is None else str(expected_path),
        "output_csv": str(output_csv),
        "rows": len(records),
        "passed": len(records) - len(unresolved),
        "unresolved": len(unresolved),
        "top_failure_reasons": {
            str(reason): int(count)
            for reason, count in __import__("collections").Counter(row["failure_reason"] for row in unresolved).items()
        },
        "unresolved_datasets": [row["dataset_id"] for row in unresolved[:200]],
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Write grep-friendly dataset audit CSV for expected and cached datasets.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected", type=Path, default=Path("sn34_discriminator/artifacts/manifests/gasbench_dataset_audit.parquet"))
    parser.add_argument("--cache-dir", type=Path, default=Path("sn34_discriminator/.local_data/sn34/gasbench_cache"))
    parser.add_argument("--output", type=Path, default=Path("sn34_discriminator/metadata/dataset_audit.csv"))
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/b2_dataset_audit.json"))
    parser.add_argument("--modality", default="image")
    args = parser.parse_args()
    report = build_dataset_audit(args.manifest, args.output, args.report, args.cache_dir, args.expected, modality=args.modality)
    print(f"dataset audit {report['status']}: rows={report['rows']} unresolved={report['unresolved']} csv={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
