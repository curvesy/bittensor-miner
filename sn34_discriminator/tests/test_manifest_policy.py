from pathlib import Path

import pytest

from sn34disc.data.manifest_policy import (
    DEFAULT_C2_SPLIT_MANIFEST,
    DEFAULT_TRAINING_MANIFEST,
    validate_training_manifest,
)


def test_default_training_manifest_is_active_for_f2() -> None:
    policy = validate_training_manifest(DEFAULT_TRAINING_MANIFEST)

    assert policy["status"] == "active_default"
    assert policy["allowed_use"] == "f2_training"


def test_legacy_b2_candidate_manifest_is_allowed_for_c2_reproduction() -> None:
    policy = validate_training_manifest(
        Path("sn34_discriminator/artifacts/manifests/block_b2_candidate_image_splits_size_safe.parquet")
    )

    assert policy["status"] == "legacy_b2_candidate"
    assert policy["allowed_use"] == "c2_reproduction"


def test_default_c2_alias_points_to_training_manifest() -> None:
    """Backwards-compat: imports of DEFAULT_C2_SPLIT_MANIFEST keep working."""
    assert DEFAULT_C2_SPLIT_MANIFEST == DEFAULT_TRAINING_MANIFEST


def test_proof_manifest_remains_allowed_for_smoke_runs() -> None:
    policy = validate_training_manifest(Path("sn34_discriminator/artifacts/manifests/proof_balanced_image_splits.parquet"))

    assert policy["status"] == "proof_allowed"
    assert policy["allowed_use"] == "proof_smoke_only"


def test_deprecated_block_b_candidate_manifest_is_blocked() -> None:
    with pytest.raises(ValueError, match="deprecated for F.2/C.2 training"):
        validate_training_manifest(Path("sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits.parquet"))


def test_deprecated_block_b_candidate_manifest_can_be_explicitly_reproduced() -> None:
    policy = validate_training_manifest(
        Path("sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits_size_safe.parquet"),
        allow_deprecated=True,
    )

    assert policy["status"] == "deprecated_allowed"
    assert policy["allowed_use"] == "reproduction_only"
