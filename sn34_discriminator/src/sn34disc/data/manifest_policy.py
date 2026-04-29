from __future__ import annotations

from pathlib import Path
from typing import Any


DEFAULT_C2_SPLIT_MANIFEST = Path(
    "sn34_discriminator/artifacts/manifests/block_b2_candidate_image_splits_size_safe.parquet"
)
DEFAULT_B2_CACHE_MANIFEST = Path(
    "sn34_discriminator/artifacts/manifests/block_b2_cached_images_manifest_strict_deduped_size_safe.parquet"
)
DEFAULT_B2_VALIDATION_SLICE_DIR = Path("sn34_discriminator/artifacts/manifests/b2_validation_slices")

DEPRECATED_CANDIDATE_MANIFEST_NAMES = frozenset(
    {
        "block_b_candidate_image_splits.parquet",
        "block_b_candidate_image_splits_size_safe.parquet",
    }
)
PROOF_MANIFEST_NAMES = frozenset(
    {
        "proof_balanced_image_splits.parquet",
        "proof_balanced_image_splits_deduped.parquet",
    }
)


def validate_training_manifest(manifest_path: Path, *, allow_deprecated: bool = False) -> dict[str, Any]:
    """Guard C.2 training against accidentally using stale pre-B.2 candidate splits."""
    name = manifest_path.name
    if name == DEFAULT_C2_SPLIT_MANIFEST.name:
        status = "active_default"
        allowed_use = "candidate_training"
    elif name in PROOF_MANIFEST_NAMES:
        status = "proof_allowed"
        allowed_use = "proof_smoke_only"
    elif name in DEPRECATED_CANDIDATE_MANIFEST_NAMES:
        if not allow_deprecated:
            raise ValueError(
                f"{manifest_path} is deprecated for C.2 training. Use "
                f"{DEFAULT_C2_SPLIT_MANIFEST} or pass --allow-deprecated-manifest "
                "only for an explicit reproduction run."
            )
        status = "deprecated_allowed"
        allowed_use = "reproduction_only"
    else:
        status = "custom_allowed"
        allowed_use = "custom_training"

    return {
        "status": status,
        "allowed_use": allowed_use,
        "manifest_path": str(manifest_path),
        "default_c2_manifest": str(DEFAULT_C2_SPLIT_MANIFEST),
        "allow_deprecated_manifest": bool(allow_deprecated),
    }
