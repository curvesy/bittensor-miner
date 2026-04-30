from __future__ import annotations

import io
import random
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

AugLevel = Literal["off", "l1", "l2", "l3", "l4", "mixed"]


@dataclass(frozen=True)
class HierarchicalAugmentConfig:
    level: AugLevel = "off"
    p_l1: float = 0.25
    p_l2: float = 0.30
    p_l3: float = 0.30
    p_l4: float = 0.15
    seed: int = 34

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _resize_roundtrip(img: Image.Image, rng: random.Random, scale: tuple[float, float]) -> Image.Image:
    width, height = img.size
    factor = rng.uniform(*scale)
    resized = img.resize((max(16, int(width * factor)), max(16, int(height * factor))), Image.Resampling.BILINEAR)
    return resized.resize((width, height), Image.Resampling.BILINEAR)


def _gaussian_blur(img: Image.Image, rng: random.Random, sigma: tuple[float, float]) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(*sigma)))


def _color_jitter(img: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    out = img
    out = ImageEnhance.Brightness(out).enhance(1.0 + rng.uniform(-strength, strength))
    out = ImageEnhance.Contrast(out).enhance(1.0 + rng.uniform(-strength, strength))
    out = ImageEnhance.Color(out).enhance(1.0 + rng.uniform(-strength, strength))
    return out


def _gaussian_noise(img: Image.Image, rng: random.Random, sigma: float) -> Image.Image:
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    np_rng = np.random.default_rng(rng.randrange(0, 2**32 - 1))
    noise = np_rng.normal(0.0, sigma * 255.0, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _affine_nudge(img: Image.Image, rng: random.Random, max_translate: float = 0.03) -> Image.Image:
    width, height = img.size
    dx = int(rng.uniform(-max_translate, max_translate) * width)
    dy = int(rng.uniform(-max_translate, max_translate) * height)
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy), resample=Image.Resampling.BILINEAR)


def _ops_for_level(level: str, rng: random.Random):
    if level == "l2":
        return [
            lambda img: _jpeg_roundtrip(img, rng.randint(75, 92)),
            lambda img: _resize_roundtrip(img, rng, (0.70, 0.92)),
            lambda img: _gaussian_blur(img, rng, (0.2, 0.8)),
            lambda img: _color_jitter(img, rng, 0.08),
        ], rng.randint(1, 3)
    if level == "l3":
        return [
            lambda img: _jpeg_roundtrip(img, rng.randint(55, 78)),
            lambda img: _resize_roundtrip(img, rng, (0.50, 0.82)),
            lambda img: _gaussian_blur(img, rng, (0.5, 1.2)),
            lambda img: _color_jitter(img, rng, 0.14),
            lambda img: _gaussian_noise(img, rng, 0.025),
        ], rng.randint(3, 5)
    if level == "l4":
        return [
            lambda img: _jpeg_roundtrip(img, rng.randint(38, 62)),
            lambda img: _resize_roundtrip(img, rng, (0.35, 0.70)),
            lambda img: _gaussian_blur(img, rng, (0.8, 1.8)),
            lambda img: _color_jitter(img, rng, 0.20),
            lambda img: _gaussian_noise(img, rng, 0.05),
            lambda img: _affine_nudge(img, rng, 0.03),
        ], 6
    return [], 0


def sample_level(config: HierarchicalAugmentConfig, rng: random.Random) -> str:
    if config.level != "mixed":
        return config.level
    total = config.p_l1 + config.p_l2 + config.p_l3 + config.p_l4
    if total <= 0:
        return "off"
    r = rng.random() * total
    if r < config.p_l1:
        return "l1"
    if r < config.p_l1 + config.p_l2:
        return "l2"
    if r < config.p_l1 + config.p_l2 + config.p_l3:
        return "l3"
    return "l4"


def apply_hierarchical_augmentation(
    img: Image.Image,
    config: HierarchicalAugmentConfig,
    sample_seed: int,
) -> Image.Image:
    rng = random.Random(int(config.seed) + int(sample_seed))
    level = sample_level(config, rng)
    if level in {"off", "l1"}:
        return img.convert("RGB")
    ops, n_ops = _ops_for_level(level, rng)
    chosen = rng.sample(ops, k=min(n_ops, len(ops)))
    out = img.convert("RGB")
    for op in chosen:
        out = op(out)
    return out.convert("RGB")
