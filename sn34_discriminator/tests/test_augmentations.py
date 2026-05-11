from PIL import Image

from sn34disc.training.augmentations import HierarchicalAugmentConfig, apply_hierarchical_augmentation, sample_level


def _image() -> Image.Image:
    return Image.new("RGB", (64, 48), color=(128, 96, 64))


def test_l1_preserves_size_and_mode() -> None:
    out = apply_hierarchical_augmentation(_image(), HierarchicalAugmentConfig(level="l1"), sample_seed=1)

    assert out.size == (64, 48)
    assert out.mode == "RGB"


def test_l4_is_deterministic_for_same_seed() -> None:
    cfg = HierarchicalAugmentConfig(level="l4", seed=34)

    a = apply_hierarchical_augmentation(_image(), cfg, sample_seed=7)
    b = apply_hierarchical_augmentation(_image(), cfg, sample_seed=7)

    assert list(a.getdata()) == list(b.getdata())


def test_l4_changes_pixels_for_simple_input() -> None:
    cfg = HierarchicalAugmentConfig(level="l4", seed=34)

    out = apply_hierarchical_augmentation(_image(), cfg, sample_seed=7)

    assert list(out.getdata()) != list(_image().getdata())


def test_l5_overlay_handles_portrait_images() -> None:
    cfg = HierarchicalAugmentConfig(level="l5", seed=34)
    image = Image.new("RGB", (300, 450), color=(128, 96, 64))

    for sample_seed in range(128):
        out = apply_hierarchical_augmentation(image, cfg, sample_seed=sample_seed)
        assert out.size == image.size
        assert out.mode == "RGB"


def test_mixed_sampler_can_emit_all_levels() -> None:
    cfg = HierarchicalAugmentConfig(level="mixed", seed=34)
    levels = {sample_level(cfg, __import__("random").Random(seed)) for seed in range(200)}

    assert {"l1", "l2", "l3", "l4"}.issubset(levels)
