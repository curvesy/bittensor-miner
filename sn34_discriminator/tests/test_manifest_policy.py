from pathlib import Path

import pytest

from sn34disc.data.manifest_policy import DEFAULT_C2_SPLIT_MANIFEST, validate_training_manifest


def test_default_c2_manifest_is_active_candidate_training() -> None:
    policy = validate_training_manifest(DEFAULT_C2_SPLIT_MANIFEST)

    assert policy["status"] == "active_default"
    assert policy["allowed_use"] == "candidate_training"


def test_proof_manifest_remains_allowed_for_smoke_runs() -> None:
    policy = validate_training_manifest(Path("sn34_discriminator/artifacts/manifests/proof_balanced_image_splits.parquet"))

    assert policy["status"] == "proof_allowed"
    assert policy["allowed_use"] == "proof_smoke_only"


def test_deprecated_block_b_candidate_manifest_is_blocked() -> None:
    with pytest.raises(ValueError, match="deprecated for C.2 training"):
        validate_training_manifest(Path("sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits.parquet"))


def test_deprecated_block_b_candidate_manifest_can_be_explicitly_reproduced() -> None:
    policy = validate_training_manifest(
        Path("sn34_discriminator/artifacts/manifests/block_b_candidate_image_splits_size_safe.parquet"),
        allow_deprecated=True,
    )

    assert policy["status"] == "deprecated_allowed"
    assert policy["allowed_use"] == "reproduction_only"
