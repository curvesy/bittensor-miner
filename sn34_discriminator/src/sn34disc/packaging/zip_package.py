from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from .common import sha256_file, write_json


ALLOWED_NAMES = {"model_config.yaml", "model.py", "config.json", "preprocessor_config.json"}


def package_files(package_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(Path(package_dir).iterdir()):
        if not path.is_file():
            continue
        if path.name in ALLOWED_NAMES or path.suffix == ".safetensors":
            files.append(path)
    names = {path.name for path in files}
    missing = sorted({"model_config.yaml", "model.py"} - names)
    if missing:
        raise FileNotFoundError(f"missing required files: {missing}")
    if not any(path.suffix == ".safetensors" for path in files):
        raise FileNotFoundError("missing *.safetensors weights file")
    return files


def zip_package(package_dir: Path, output_zip: Path) -> dict[str, object]:
    package_dir = Path(package_dir)
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    files = package_files(package_dir)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for path in files:
            zf.write(path, arcname=path.name)
    with zipfile.ZipFile(output_zip) as zf:
        bad = zf.testzip()
    if bad is not None:
        raise ValueError(f"zip validation failed at member: {bad}")
    return {
        "status": "pass",
        "package_dir": str(package_dir),
        "zip_path": str(output_zip),
        "zip_sha256": sha256_file(output_zip),
        "zip_size_bytes": output_zip.stat().st_size,
        "files": [path.name for path in files],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create SN34 package zip.")
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("output_zip", type=Path)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    report = zip_package(args.package_dir, args.output_zip)
    if args.report:
        write_json(args.report, report)
    print(f"wrote {args.output_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
