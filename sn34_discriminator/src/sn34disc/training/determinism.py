from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import torch


_CUBLAS_CONFIG = os.environ["CUBLAS_WORKSPACE_CONFIG"]


@dataclass(frozen=True)
class DeterminismConfig:
    seed: int
    cublas_workspace_config: str
    use_deterministic_algorithms: bool
    deterministic_warn_only: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    fill_uninitialized_memory: bool | None


def configure_determinism(seed: int, *, strict: bool = True) -> DeterminismConfig:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True, warn_only=not strict)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    fill_uninitialized_memory: bool | None = None
    deterministic_utils = getattr(torch.utils, "deterministic", None)
    if deterministic_utils is not None and hasattr(deterministic_utils, "fill_uninitialized_memory"):
        deterministic_utils.fill_uninitialized_memory = True
        fill_uninitialized_memory = bool(deterministic_utils.fill_uninitialized_memory)

    return DeterminismConfig(
        seed=int(seed),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        use_deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
        deterministic_warn_only=not strict,
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        fill_uninitialized_memory=fill_uninitialized_memory,
    )


def make_dataloader_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def make_worker_init_fn(seed: int) -> Callable[[int], None]:
    def _init(worker_id: int) -> None:
        worker_seed = (int(seed) + int(worker_id)) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init


def determinism_report(config: DeterminismConfig) -> dict[str, object]:
    return asdict(config)
