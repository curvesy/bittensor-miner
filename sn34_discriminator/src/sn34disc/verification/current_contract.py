from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from sn34disc.packaging.common import sha256_file, write_json


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _contains(text: str, pattern: str) -> bool:
    return re.search(pattern, text, flags=re.MULTILINE | re.DOTALL) is not None


def verify_contract(repo_root: Path) -> dict[str, Any]:
    bitmind = repo_root / "bitmind-subnet"
    gasbench = repo_root / "gasbench"
    files = {
        "bitmind_version": bitmind / "VERSION",
        "bitmind_cli": bitmind / "gas" / "cli.py",
        "bitmind_config": bitmind / "gas" / "config.py",
        "gasbench_cli": gasbench / "src" / "gasbench" / "cli.py",
        "gasbench_constants": gasbench / "src" / "gasbench" / "constants.py",
        "safetensors_doc": gasbench / "docs" / "Safetensors.md",
    }
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        return {"status": "fail", "missing_files": missing}

    bitmind_cli = _read(files["bitmind_cli"])
    gasbench_cli = _read(files["gasbench_cli"])
    constants = _read(files["gasbench_constants"])
    spec = _read(files["safetensors_doc"])

    checks = {
        "safetensors_required": "safetensors" in spec.lower() and "ONNX format is no longer accepted" in spec,
        "load_model_required": "def load_model" in spec and "weights_path" in spec,
        "binary_logits": "[batch_size, num_classes]" in spec and "num_classes: 2" in spec,
        "uint8_image_input": "uint8" in spec and "[B, 3, H, W]" in spec,
        "semisynthetic_maps_to_synthetic": '"semisynthetic": 1' in constants,
        "gasbench_accepts_image_model_dir": "--image-model" in gasbench_cli and "model_config.yaml" in gasbench_cli,
        "push_uses_zip_flags": "--image-model" in bitmind_cli and "--video-model" in bitmind_cli and "--audio-model" in bitmind_cli,
        "push_vertical_flag": "--vertical" in bitmind_cli and "general" in bitmind_cli and "human" in bitmind_cli,
        "blocked_imports_documented": "Blocked" in spec and "requests" in spec and "pickle" in spec,
    }
    status = "pass" if all(checks.values()) else "fail"
    return {
        "status": status,
        "checks": checks,
        "bitmind_version": files["bitmind_version"].read_text(encoding="utf-8").strip(),
        "file_hashes": {name: sha256_file(path) for name, path in files.items()},
        "notes": [
            "This verifies local cloned repo contract only.",
            "Re-run before serious training, testnet, or mainnet push.",
            "Live submissions_max still requires upload response verification later.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify current local BitMind/GASBench discriminator contract.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/current_contract_latest.json"))
    args = parser.parse_args()
    report = verify_contract(args.repo_root.resolve())
    write_json(args.report, report)
    print(f"current contract {report['status']}: {args.report}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
