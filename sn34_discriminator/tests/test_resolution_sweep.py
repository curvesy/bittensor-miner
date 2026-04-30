from PIL import Image
import pytest

from sn34disc.evaluation.resolution_sweep import resize_for_strategy, run_resolution_sweep


def test_resize_strategies_emit_locked_square_resolution() -> None:
    img = Image.new("RGB", (96, 64), color=(32, 64, 128))

    for strategy in ["center_crop", "squish", "letterbox", "random_resized_crop"]:
        out = resize_for_strategy(img, 224, strategy, seed=34, sample_id="sample")
        assert out.size == (224, 224)
        assert out.mode == "RGB"


def test_letterbox_preserves_aspect_ratio_with_padding() -> None:
    img = Image.new("RGB", (96, 48), color=(32, 64, 128))

    out = resize_for_strategy(img, 224, "letterbox", seed=34, sample_id="sample")

    assert out.size == (224, 224)
    assert out.getpixel((112, 0)) == (127, 127, 127)
    assert out.getpixel((112, 112)) == (32, 64, 128)


def test_random_resized_crop_is_deterministic_for_sample_id() -> None:
    img = Image.new("RGB", (96, 64), color=(32, 64, 128))

    a = resize_for_strategy(img, 224, "random_resized_crop", seed=34, sample_id="sample")
    b = resize_for_strategy(img, 224, "random_resized_crop", seed=34, sample_id="sample")

    assert list(a.getdata()) == list(b.getdata())


def test_resolution_sweep_rejects_non_vit16_multiple(tmp_path) -> None:
    with pytest.raises(ValueError, match="multiple of 16"):
        run_resolution_sweep(
            manifest=tmp_path / "missing.parquet",
            model_name="unused",
            head_safetensors=tmp_path / "head.safetensors",
            output_dir=tmp_path,
            report_path=tmp_path / "report.json",
            resolutions=[488],
            resize_strategies=["squish"],
        )
