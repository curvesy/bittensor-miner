from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML file must contain a mapping: {path}")
    return data


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def load_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"JSON file must contain an object: {path}")
    return data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_size_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in Path(path).rglob("*") if item.is_file())


def load_model_module(model_py: Path) -> ModuleType:
    module_name = f"sn34_package_model_{time.time_ns()}"
    spec = importlib.util.spec_from_file_location(module_name, Path(model_py))
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not create import spec for {model_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    return module


def package_required_paths(package_dir: Path) -> tuple[Path, Path, Path]:
    package_dir = Path(package_dir)
    config_path = package_dir / "model_config.yaml"
    model_py = package_dir / "model.py"
    if not config_path.exists():
        raise FileNotFoundError(f"missing model_config.yaml: {config_path}")
    if not model_py.exists():
        raise FileNotFoundError(f"missing model.py: {model_py}")
    config = load_yaml(config_path)
    weights_file = config.get("model", {}).get("weights_file", "model.safetensors")
    weights_path = package_dir / str(weights_file)
    if not weights_path.exists():
        raise FileNotFoundError(f"missing weights file: {weights_path}")
    return config_path, model_py, weights_path


def set_offline_env(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        {
            "HF_HOME": str(cache_dir),
            "HF_HUB_CACHE": str(cache_dir / "hub"),
            "TRANSFORMERS_CACHE": str(cache_dir / "transformers"),
            "HF_DATASETS_CACHE": str(cache_dir / "datasets"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
    )
