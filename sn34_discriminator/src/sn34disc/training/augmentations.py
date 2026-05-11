from __future__ import annotations

import io
import math
import random
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

AugLevel = Literal["off", "l1", "l2", "l3", "l4", "l5", "mixed", "lpt"]


@dataclass(frozen=True)
class HierarchicalAugmentConfig:
    level: AugLevel = "off"
    p_l1: float = 0.25
    p_l2: float = 0.30
    p_l3: float = 0.30
    p_l4: float = 0.15
    seed: int = 34
    lpt_severity_mu: float = 3.0
    lpt_severity_sigma: float = 1.0
    lpt_severity_lo: int = 0
    lpt_severity_hi: int = 5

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


# ── 2026 LPT/PMM additional distortion primitives ─────────────────────────────


def _speckle_noise(img: Image.Image, rng: random.Random, sigma: float) -> Image.Image:
    """Multiplicative noise: arr * (1 + N(0, sigma)). Models sensor speckle."""
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    np_rng = np.random.default_rng(rng.randrange(0, 2**32 - 1))
    noise = np_rng.normal(0.0, sigma, size=arr.shape)
    arr = np.clip(arr * (1.0 + noise), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _moire_overlay(img: Image.Image, rng: random.Random, amplitude: float, freq_range: tuple[float, float]) -> Image.Image:
    """Sinusoidal moire pattern overlay (random freq + angle). Models screenshot/rescan artifacts."""
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    h, w, _ = arr.shape
    freq = rng.uniform(*freq_range)
    angle = rng.uniform(0.0, math.pi)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    pattern = np.sin(2.0 * math.pi * freq * (xx * math.cos(angle) + yy * math.sin(angle)) / float(min(h, w)))
    arr = np.clip(arr + (pattern[:, :, None] * (amplitude * 255.0)), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _tone_curve(img: Image.Image, rng: random.Random, gamma_range: tuple[float, float], contrast_range: tuple[float, float]) -> Image.Image:
    """Gamma + sigmoid contrast. Models tone-mapping / HDR pipeline artifacts."""
    arr = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    gamma = rng.uniform(*gamma_range)
    contrast = rng.uniform(*contrast_range)
    arr = np.power(arr, gamma)
    if abs(contrast) > 1e-3:
        arr = 1.0 / (1.0 + np.exp(-contrast * (arr - 0.5)))
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _color_shift(img: Image.Image, rng: random.Random, max_shift: float) -> Image.Image:
    """Per-channel constant pixel offset. Models WB / color cast."""
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    np_rng = np.random.default_rng(rng.randrange(0, 2**32 - 1))
    shift = np_rng.uniform(-max_shift, max_shift, size=(1, 1, 3)).astype(np.float32)
    arr = np.clip(arr + shift, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _to_grayscale(img: Image.Image, rng: random.Random, p_full: float = 0.4) -> Image.Image:
    """Full grayscale (with prob p_full) or partial desaturation."""
    if rng.random() < p_full:
        return img.convert("L").convert("RGB")
    factor = rng.uniform(0.0, 0.5)
    return ImageEnhance.Color(img.convert("RGB")).enhance(factor)


def _pixelation(img: Image.Image, rng: random.Random, factor_range: tuple[float, float]) -> Image.Image:
    """Down-up resample with NEAREST. Models sprite / low-res sources."""
    factor = rng.uniform(*factor_range)
    w, h = img.size
    sw = max(8, int(w * factor))
    sh = max(8, int(h * factor))
    return img.resize((sw, sh), Image.Resampling.NEAREST).resize((w, h), Image.Resampling.NEAREST)


def _overlay_blend(img: Image.Image, rng: random.Random, alpha_range: tuple[float, float]) -> Image.Image:
    """Random gradient/checker overlay alpha-blended. Models compositing artifacts."""
    w, h = img.size
    alpha = rng.uniform(*alpha_range)
    np_rng = np.random.default_rng(rng.randrange(0, 2**32 - 1))
    # 50/50: linear gradient or low-frequency noise overlay
    if np_rng.uniform() < 0.5:
        grad = np.linspace(0, 255, w, dtype=np.float32)[None, :].repeat(h, axis=0)
        if np_rng.uniform() < 0.5:
            grad = np.linspace(0, 255, h, dtype=np.float32)[:, None].repeat(w, axis=1)
        overlay = np.stack([grad] * 3, axis=-1).astype(np.uint8)
    else:
        small = np_rng.integers(0, 256, size=(max(4, h // 32), max(4, w // 32), 3), dtype=np.uint8)
        overlay = np.array(Image.fromarray(small).resize((w, h), Image.Resampling.BILINEAR))
    out = (np.asarray(img.convert("RGB")).astype(np.float32) * (1.0 - alpha)
           + overlay.astype(np.float32) * alpha)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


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
            lambda img: _color_shift(img, rng, 12.0),
            lambda img: _tone_curve(img, rng, (0.85, 1.20), (0.0, 1.5)),
        ], rng.randint(3, 5)
    if level == "l4":
        return [
            lambda img: _jpeg_roundtrip(img, rng.randint(38, 62)),
            lambda img: _resize_roundtrip(img, rng, (0.35, 0.70)),
            lambda img: _gaussian_blur(img, rng, (0.8, 1.8)),
            lambda img: _color_jitter(img, rng, 0.20),
            lambda img: _gaussian_noise(img, rng, 0.05),
            lambda img: _affine_nudge(img, rng, 0.03),
            lambda img: _speckle_noise(img, rng, 0.06),
            lambda img: _color_shift(img, rng, 22.0),
            lambda img: _tone_curve(img, rng, (0.7, 1.4), (0.0, 2.5)),
            lambda img: _to_grayscale(img, rng, p_full=0.2),
        ], rng.randint(4, 6)
    if level == "l5":
        return [
            lambda img: _jpeg_roundtrip(img, rng.randint(25, 50)),
            lambda img: _resize_roundtrip(img, rng, (0.20, 0.55)),
            lambda img: _gaussian_blur(img, rng, (1.2, 2.5)),
            lambda img: _color_jitter(img, rng, 0.28),
            lambda img: _gaussian_noise(img, rng, 0.08),
            lambda img: _speckle_noise(img, rng, 0.10),
            lambda img: _moire_overlay(img, rng, amplitude=0.10, freq_range=(2.0, 8.0)),
            lambda img: _tone_curve(img, rng, (0.6, 1.6), (0.0, 3.0)),
            lambda img: _color_shift(img, rng, 32.0),
            lambda img: _to_grayscale(img, rng, p_full=0.3),
            lambda img: _pixelation(img, rng, (0.30, 0.55)),
            lambda img: _overlay_blend(img, rng, (0.05, 0.18)),
            lambda img: _affine_nudge(img, rng, 0.04),
        ], rng.randint(5, 7)
    return [], 0


def _sample_severity_gaussian(rng: random.Random, mu: float, sigma: float, lo: int, hi: int) -> int:
    s = rng.gauss(float(mu), float(sigma))
    return int(max(lo, min(hi, round(s))))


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


# severity (0..5) -> level name. severity=0 = clean, severity 1..5 = l1..l5.
_SEVERITY_TO_LEVEL = {0: "off", 1: "l1", 2: "l2", 3: "l3", 4: "l4", 5: "l5"}


def apply_hierarchical_augmentation(
    img: Image.Image,
    config: HierarchicalAugmentConfig,
    sample_seed: int,
) -> Image.Image:
    rng = random.Random(int(config.seed) + int(sample_seed))

    if config.level == "lpt":
        # 2026 LPT: Gaussian severity sampler ~ N(mu, sigma) clamped to [lo, hi].
        # Maps severity int -> level. Severity 0 = pass-through clean.
        severity = _sample_severity_gaussian(
            rng,
            mu=config.lpt_severity_mu,
            sigma=config.lpt_severity_sigma,
            lo=config.lpt_severity_lo,
            hi=config.lpt_severity_hi,
        )
        level = _SEVERITY_TO_LEVEL.get(severity, "l3")
    else:
        level = sample_level(config, rng)

    if level in {"off", "l1"}:
        return img.convert("RGB")
    ops, n_ops = _ops_for_level(level, rng)
    if not ops:
        return img.convert("RGB")
    chosen = rng.sample(ops, k=min(n_ops, len(ops)))
    out = img.convert("RGB")
    for op in chosen:
        out = op(out)
    return out.convert("RGB")
