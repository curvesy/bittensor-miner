from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.distributed as dist
import torch.nn as nn

from sn34disc.data.common import write_json


@dataclass(frozen=True)
class Fsdp2Config:
    enabled: bool = True
    param_dtype: str = "bfloat16"
    reduce_dtype: str = "float32"
    reshard_after_forward: bool | None = None
    shard_leaf_modules: bool = True


def _dtype_from_name(name: str) -> torch.dtype:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"unsupported dtype: {name}")


def fsdp2_available() -> bool:
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except Exception:
        return False
    return dist.is_available()


def iter_transformer_leaf_modules(module: nn.Module) -> Iterable[nn.Module]:
    """Yield parameterized leaf modules for bottom-up FSDP2 sharding."""
    for child in module.modules():
        if child is module:
            continue
        if any(child.children()):
            continue
        if any(param.requires_grad for param in child.parameters(recurse=False)):
            yield child


def apply_fsdp2(model: nn.Module, config: Fsdp2Config | None = None) -> nn.Module:
    """
    Apply PyTorch FSDP2 in-place.

    The optimizer must be constructed after this function returns because
    fully_shard converts parameters to DTensor in-place.
    """
    config = config or Fsdp2Config()
    if not config.enabled:
        return model
    if not fsdp2_available():
        raise RuntimeError("FSDP2 fully_shard is not available in this PyTorch build")

    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp_policy = MixedPrecisionPolicy(
        param_dtype=_dtype_from_name(config.param_dtype),
        reduce_dtype=_dtype_from_name(config.reduce_dtype),
    )
    if config.shard_leaf_modules:
        for child in iter_transformer_leaf_modules(model):
            fully_shard(child, mp_policy=mp_policy)
    fully_shard(model, mp_policy=mp_policy, reshard_after_forward=config.reshard_after_forward)
    return model


def _init_single_rank_process_group(device: torch.device) -> bool:
    if dist.is_initialized():
        return False
    backend = "nccl" if device.type == "cuda" else "gloo"
    fd, init_path = tempfile.mkstemp(prefix="sn34_fsdp2_", suffix=".dist")
    os.close(fd)
    dist.init_process_group(
        backend=backend,
        init_method=f"file://{init_path}",
        rank=0,
        world_size=1,
    )
    return True


def run_fsdp2_toy_backward(device_name: str = "auto", steps: int = 2) -> dict[str, object]:
    if not fsdp2_available():
        return {"status": "skip", "reason": "fsdp2_unavailable"}

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type != "cuda":
        return {
            "status": "skip",
            "reason": "cuda_unavailable",
            "device": str(device),
            "note": "FSDP2 toy backward is intended for the rental CUDA box.",
        }
    if device.type == "cuda":
        torch.cuda.set_device(device.index)

    initialized_here = _init_single_rank_process_group(device)
    try:
        torch.manual_seed(34)
        model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 2)).to(device)
        apply_fsdp2(model, Fsdp2Config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses: list[float] = []
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            x = torch.randn(4, 8, device=device)
            y = torch.tensor([0, 1, 0, 1], device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite FSDP2 toy loss at step {step}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        return {
            "status": "pass",
            "device": str(device),
            "steps": int(steps),
            "losses": losses,
            "fsdp2_config": asdict(Fsdp2Config()),
        }
    finally:
        if initialized_here and dist.is_initialized():
            dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a tiny FSDP2 fully_shard backward self-test.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    report = run_fsdp2_toy_backward(args.device, args.steps)
    if args.report:
        write_json(args.report, report)
    print(f"fsdp2 self-test {report['status']}: {report}")
    return 0 if report["status"] in {"pass", "skip"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
