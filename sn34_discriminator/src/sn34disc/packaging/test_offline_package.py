from __future__ import annotations

import argparse
import socket
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch

from .common import load_model_module, load_yaml, package_required_paths, set_offline_env, write_json
from .common import load_json


@contextmanager
def block_network() -> Any:
    original_socket = socket.socket
    original_create_connection = socket.create_connection

    def _blocked(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("network access is blocked during offline package test")

    socket.socket = _blocked  # type: ignore[assignment]
    socket.create_connection = _blocked  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket = original_socket  # type: ignore[assignment]
        socket.create_connection = original_create_connection  # type: ignore[assignment]


def _load_model(package_dir: Path) -> tuple[torch.nn.Module, dict[str, Any], Path]:
    config_path, model_py, weights_path = package_required_paths(package_dir)
    config = load_yaml(config_path)
    module = load_model_module(model_py)
    if not hasattr(module, "load_model"):
        raise ValueError("model.py must define load_model(weights_path, num_classes=2, **kwargs)")
    model_config = dict(config.get("model", {}))
    model_config.pop("weights_file", None)
    try:
        model = module.load_model(str(weights_path), **model_config)
    except TypeError:
        model = module.load_model(str(weights_path), num_classes=model_config.get("num_classes", 2))
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"load_model returned {type(model)}, expected torch.nn.Module")
    return model.eval(), config, weights_path


def _image_tensor(batch_size: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    total = batch_size * 3 * height * width
    base = torch.arange(total, dtype=torch.int64, device=device).reshape(batch_size, 3, height, width)
    return base.remainder(251).to(torch.uint8)


def _run_device(
    model: torch.nn.Module,
    config: dict[str, Any],
    device: torch.device,
    batch_sizes: list[int],
    dtype_name: str,
) -> list[dict[str, Any]]:
    resize = config.get("preprocessing", {}).get("resize", [224, 224])
    height, width = int(resize[0]), int(resize[1])
    num_classes = int(config.get("model", {}).get("num_classes", 2))
    model = model.to(device).eval()
    results: list[dict[str, Any]] = []
    if dtype_name == "fp32":
        autocast_context = nullcontext
    elif dtype_name == "bf16":
        autocast_context = lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    else:
        raise ValueError(f"unsupported offline test dtype: {dtype_name}")
    for batch_size in batch_sizes:
        x = _image_tensor(batch_size, height, width, device)
        start = time.perf_counter()
        with torch.inference_mode(), autocast_context():
            y1 = model(x)
            y2 = model(x.clone())
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if hasattr(y1, "logits"):
            y1 = y1.logits
            y2 = y2.logits
        if isinstance(y1, tuple):
            y1 = y1[0]
            y2 = y2[0]
        if y1.shape != (batch_size, num_classes):
            raise ValueError(f"bad output shape {tuple(y1.shape)}, expected {(batch_size, num_classes)}")
        if not bool(torch.isfinite(y1).all().item()):
            raise ValueError(f"non-finite logits for batch size {batch_size} on {device} dtype={dtype_name}")
        max_repeat_diff = float((y1.float() - y2.float()).abs().max().item())
        if max_repeat_diff > 0.0:
            raise ValueError(f"non-deterministic logits diff={max_repeat_diff} dtype={dtype_name}")
        results.append(
            {
                "device": str(device),
                "test_dtype": dtype_name,
                "batch_size": batch_size,
                "shape": list(y1.shape),
                "dtype": str(y1.dtype),
                "finite": True,
                "max_repeat_diff": max_repeat_diff,
                "logits_signature": [round(float(v), 8) for v in y1.float().flatten()[: min(16, y1.numel())].cpu().tolist()],
                "elapsed_ms": elapsed_ms,
            }
        )
    return results


def _stable_golden_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stable = []
    for item in results:
        stable.append(
            {
                "device": item["device"],
                "test_dtype": item["test_dtype"],
                "batch_size": item["batch_size"],
                "shape": item["shape"],
                "dtype": item["dtype"],
                "logits_signature": item["logits_signature"],
            }
        )
    return stable


def test_package(
    package_dir: Path,
    batch_sizes: list[int] | None = None,
    dtypes: list[str] | None = None,
    golden_report: Path | None = None,
    update_golden: bool = False,
) -> dict[str, Any]:
    batch_sizes = batch_sizes or [1, 2, 4, 8]
    dtypes = dtypes or ["fp32", "bf16"]
    with tempfile.TemporaryDirectory(prefix="sn34_empty_hf_cache_") as tmp:
        set_offline_env(Path(tmp))
        load_start = time.perf_counter()
        with block_network():
            model, config, weights_path = _load_model(Path(package_dir))
            load_ms = (time.perf_counter() - load_start) * 1000.0
            results = []
            for dtype_name in dtypes:
                results.extend(_run_device(model, config, torch.device("cpu"), batch_sizes, dtype_name))
            gpu_available = torch.cuda.is_available()
            if gpu_available:
                for dtype_name in dtypes:
                    results.extend(_run_device(model, config, torch.device("cuda"), batch_sizes, dtype_name))
        report = {
            "status": "pass",
            "package_dir": str(package_dir),
            "weights_path": str(weights_path),
            "load_ms": load_ms,
            "gpu_available": gpu_available,
            "batch_sizes": batch_sizes,
            "dtypes": dtypes,
            "network_blocked": True,
            "results": results,
        }
        if golden_report:
            golden_report = Path(golden_report)
            stable_results = _stable_golden_results(results)
            if update_golden or not golden_report.exists():
                existed = golden_report.exists()
                write_json(golden_report, {"status": "golden", "results": stable_results})
                report["golden_status"] = "updated" if existed else "created"
                report["golden_report"] = str(golden_report)
            else:
                golden = load_json(golden_report)
                expected = golden.get("results", [])
                if expected != stable_results:
                    raise ValueError(f"golden logits regression mismatch: {golden_report}")
                report["golden_status"] = "pass"
                report["golden_report"] = str(golden_report)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline package smoke test.")
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--batch-sizes", type=int, nargs="*", default=[1, 2, 4, 8])
    parser.add_argument("--dtypes", nargs="*", default=["fp32", "bf16"], choices=["fp32", "bf16"])
    parser.add_argument("--golden-report", type=Path, default=None)
    parser.add_argument("--update-golden", action="store_true")
    args = parser.parse_args()
    try:
        report = test_package(args.package_dir, args.batch_sizes, args.dtypes, args.golden_report, args.update_golden)
    except Exception as exc:
        report = {"status": "fail", "package_dir": str(args.package_dir), "error": repr(exc)}
        if args.report:
            write_json(args.report, report)
        print(report["error"])
        return 1
    if args.report:
        write_json(args.report, report)
    print("offline package test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
