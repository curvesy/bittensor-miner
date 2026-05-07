from __future__ import annotations

from pathlib import Path
from typing import Any

from sn34disc.data.common import project_root

# Canonical F.2 default = B.2.9 balanced split. The older B.2 candidate manifest
# remains accepted (custom_allowed) for the C.2 reproduction path, but it is no
# longer the default. Anything older than B.2 is rejected unless explicitly
# allowed via --allow-deprecated-manifest.
DEFAULT_TRAINING_MANIFEST = project_root() / "artifacts/manifests/block_b29_balanced_splits.parquet"

# Backwards-compat alias — older code paths import DEFAULT_C2_SPLIT_MANIFEST.
# Pointing it at the new default keeps anything that imported the constant
# automatically up-to-date for F.2.
DEFAULT_C2_SPLIT_MANIFEST = DEFAULT_TRAINING_MANIFEST

DEFAULT_B2_CACHE_MANIFEST = project_root() / "artifacts/manifests/block_b2_cached_images_manifest_strict_deduped_size_safe.parquet"
DEFAULT_B2_VALIDATION_SLICE_DIR = project_root() / "artifacts/manifests/b2_validation_slices"

# Pre-B.2 candidate manifests — disabled by default to prevent silent training
# on weak data. Pass --allow-deprecated-manifest if you really need them for
# a reproduction run.
DEPRECATED_CANDIDATE_MANIFEST_NAMES = frozenset(
    {
        "block_b_candidate_image_splits.parquet",
        "block_b_candidate_image_splits_size_safe.parquet",
    }
)
# B.2 candidate manifest — the previous default. Still allowed but flagged
# as legacy so the train_report shows what was used.
LEGACY_CANDIDATE_MANIFEST_NAMES = frozenset(
    {
        "block_b2_candidate_image_splits_size_safe.parquet",
    }
)
PROOF_MANIFEST_NAMES = frozenset(
    {
        "proof_balanced_image_splits.parquet",
        "proof_balanced_image_splits_deduped.parquet",
    }
)


def validate_training_manifest(manifest_path: Path, *, allow_deprecated: bool = False) -> dict[str, Any]:
    """Guard F.2/C.2 training against silently using stale data manifests.

    F.2 expects the B.2.9 balanced split. The older B.2 candidate manifest is
    accepted but flagged as legacy (status="legacy_b2_candidate"). Pre-B.2
    manifests are rejected unless allow_deprecated=True.
    """
    name = manifest_path.name
    if name == DEFAULT_TRAINING_MANIFEST.name:
        status = "active_default"
        allowed_use = "f2_training"
    elif name in LEGACY_CANDIDATE_MANIFEST_NAMES:
        status = "legacy_b2_candidate"
        allowed_use = "c2_reproduction"
    elif name in PROOF_MANIFEST_NAMES:
        status = "proof_allowed"
        allowed_use = "proof_smoke_only"
    elif name in DEPRECATED_CANDIDATE_MANIFEST_NAMES:
        if not allow_deprecated:
            raise ValueError(
                f"{manifest_path} is deprecated for F.2/C.2 training. Use "
                f"{DEFAULT_TRAINING_MANIFEST} or pass --allow-deprecated-manifest "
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
        "default_training_manifest": str(DEFAULT_TRAINING_MANIFEST),
        "allow_deprecated_manifest": bool(allow_deprecated),
    }
