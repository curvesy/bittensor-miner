from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from .common import directory_size_bytes, load_json, package_required_paths, sha256_file, write_json


def _status_from_report(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"status": "missing"}
    return load_json(path)


def build_manifest(
    package_dir: Path,
    zip_path: Path | None = None,
    import_report: Path | None = None,
    offline_report: Path | None = None,
    parity_report: Path | None = None,
    package_id: str | None = None,
) -> dict[str, Any]:
    package_dir = Path(package_dir)
    config_path, model_py, _ = package_required_paths(package_dir)
    weights_files = sorted(package_dir.glob("*.safetensors"))
    package_id = package_id or package_dir.name
    return {
        "package_id": package_id,
        "model_id": package_id,
        "modality": "image",
        "vertical": "general",
        "created_at_unix": int(time.time()),
        "package_path": str(package_dir),
        "package_sha256": sha256_file(zip_path) if zip_path and zip_path.exists() else None,
        "zip_path": str(zip_path) if zip_path else None,
        "zip_size_bytes": zip_path.stat().st_size if zip_path and zip_path.exists() else None,
        "uncompressed_size_bytes": directory_size_bytes(package_dir),
        "model_py_sha256": sha256_file(model_py),
        "model_config_sha256": sha256_file(config_path),
        "weights_sha256": {path.name: sha256_file(path) for path in weights_files},
        "checkpoint_id": None,
        "calibration_id": None,
        "training_run_id": None,
        "validation_report": None,
        "debug_benchmark_id": None,
        "small_benchmark_id": None,
        "full_benchmark_id": None,
        "gasstation_benchmark_id": None,
        "slot_id": None,
        "slot_role": None,
        "previous_zip_path_for_rollback": None,
        "import_validation_status": _status_from_report(import_report),
        "offline_test_status": _status_from_report(offline_report),
        "logit_parity_status": _status_from_report(parity_report),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build package manifest.")
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("--zip", type=Path, default=None)
    parser.add_argument("--import-report", type=Path, default=None)
    parser.add_argument("--offline-report", type=Path, default=None)
    parser.add_argument("--parity-report", type=Path, default=None)
    parser.add_argument("--package-id", default=None)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(
        args.package_dir,
        zip_path=args.zip,
        import_report=args.import_report,
        offline_report=args.offline_report,
        parity_report=args.parity_report,
        package_id=args.package_id,
    )
    write_json(args.report, manifest)
    print(f"wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
