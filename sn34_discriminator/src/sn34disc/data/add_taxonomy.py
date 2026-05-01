"""Add B.2.9 taxonomy columns: domain, generator_family_type, deepfake_type."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .common import read_table, write_json, write_parquet

# (dataset_name_substring, domain, generator_family_type, deepfake_type)
# Listed most-specific first; first match wins.
TAXONOMY: list[tuple[str, str, str, str]] = [
    # ── GAS-Station ──────────────────────────────────────────────────────────
    ("gasstation-generated-images", "general", "diffusion_mixed", "fully_synthetic"),
    # ── FakeClue ─────────────────────────────────────────────────────────────
    ("fakeclue-fake-doc",        "documents", "unknown",           "doc_synthesis"),
    ("fakeclue-fake-ffpp",       "faces",     "face_swap_classical","face_swap"),
    ("fakeclue-fake-chameleon",  "general",   "diffusion_dit",     "fully_synthetic"),
    ("fakeclue-fake-genimage",   "general",   "diffusion_unet",    "fully_synthetic"),
    ("fakeclue-fake-satellite",  "satellite", "diffusion_unet",    "fully_synthetic"),
    ("fakeclue-real-doc",        "documents", "na",                "na"),
    ("fakeclue-real-ffpp",       "faces",     "na",                "na"),
    ("fakeclue-real-genimage",   "general",   "na",                "na"),
    ("fakeclue-real-satellite",  "satellite", "na",                "na"),
    # ── Nano-banana / Banana / Pica / IDNet ──────────────────────────────────
    ("nano-banana-150k",         "general",   "autoregressive",    "fully_synthetic"),
    ("bananamark-dataset",       "general",   "autoregressive",    "fully_synthetic"),
    ("pica-100k",                "general",   "diffusion_dit",     "fully_synthetic"),
    ("idnet-2025",               "documents", "diffusion_unet",    "doc_synthesis"),
    # ── GenImage / Journey / Ideogram / Kling / Aura / Imagine ──────────────
    ("genimage-midjourney",      "general",   "diffusion_unet",    "fully_synthetic"),
    ("Midjourneyv5-5K",          "general",   "diffusion_unet",    "fully_synthetic"),
    ("journeydb",                "general",   "diffusion_unet",    "fully_synthetic"),
    ("ideogram-27k",             "general",   "diffusion_dit",     "fully_synthetic"),
    ("klingai-images",           "general",   "flow_matching",     "fully_synthetic"),
    ("aura-imagegen",            "general",   "flow_matching",     "fully_synthetic"),
    ("imagine-grok",             "general",   "diffusion_dit",     "fully_synthetic"),
    ("Gen4",                     "general",   "flow_matching",     "fully_synthetic"),
    ("RunwayML",                 "general",   "flow_matching",     "fully_synthetic"),
    ("leonardo-stablecog",       "general",   "diffusion_unet",    "fully_synthetic"),
    # ── SFHQ / DALLE / SDXL / Stable-Diffusion variants ─────────────────────
    ("SFHQ-part",                "faces",     "gan",               "fully_synthetic"),
    ("Dalle-3-1M",               "general",   "diffusion_dit",     "fully_synthetic"),
    ("fake_sdxl_12k",            "general",   "diffusion_unet",    "fully_synthetic"),
    ("fake_sdxl",                "general",   "diffusion_unet",    "fully_synthetic"),
    ("Synthetic-Dog-Images",     "animals",   "diffusion_unet",    "fully_synthetic"),
    ("Synthetic-Images-Fire",    "scenes",    "diffusion_unet",    "fully_synthetic"),
    ("synthetic-dataset",        "general",   "diffusion_unet",    "fully_synthetic"),
    ("synthetic_data",           "general",   "diffusion_unet",    "fully_synthetic"),
    ("syntheticdata",            "general",   "diffusion_unet",    "fully_synthetic"),
    ("ptd-synthetic",            "general",   "diffusion_unet",    "fully_synthetic"),
    ("image_patches_raw",        "general",   "diffusion_unet",    "fully_synthetic"),
    ("stable-imagenet1k",        "general",   "diffusion_unet",    "fully_synthetic"),
    ("SDv15R",                   "general",   "diffusion_unet",    "fully_synthetic"),
    ("text-to-image-2m",         "general",   "diffusion_unet",    "fully_synthetic"),
    ("fake-animals-images",      "animals",   "diffusion_unet",    "fully_synthetic"),
    ("digi2real",                "general",   "diffusion_unet",    "fully_synthetic"),
    ("nano-receipts",            "receipts",  "diffusion_unet",    "doc_synthesis"),
    ("v14-Images-vivid",         "general",   "diffusion_unet",    "fully_synthetic"),
    ("uagd",                     "general",   "diffusion_unet",    "fully_synthetic"),
    ("fake-animals",             "animals",   "diffusion_unet",    "fully_synthetic"),
    # ── OpenFake ─────────────────────────────────────────────────────────────
    ("openfake-fake",            "general",   "diffusion_mixed",   "fully_synthetic"),
    ("openfake-real",            "general",   "na",                "na"),
    # ── Face-swap ────────────────────────────────────────────────────────────
    ("face-swap",                "faces",     "face_swap_classical","face_swap"),
    # ── REAL datasets ────────────────────────────────────────────────────────
    ("celeb-a-hq",               "faces",     "na",                "na"),
    ("ffhq-256",                 "faces",     "na",                "na"),
    ("afhq",                     "animals",   "na",                "na"),
    ("lfw",                      "faces",     "na",                "na"),
    ("fairface",                 "faces",     "na",                "na"),
    ("FaceDisguise",             "faces",     "na",                "na"),
    ("Mandrillus",               "animals",   "na",                "na"),
    ("SoloFace",                 "faces",     "na",                "na"),
    ("FDDB",                     "faces",     "na",                "na"),
    ("imdb-crop",                "faces",     "na",                "na"),
    ("idoc-mugshots",            "faces",     "na",                "na"),
    ("Aslan-mingye-OCR",         "documents", "na",                "na"),
    ("large-receipt",            "receipts",  "na",                "na"),
    ("SmartDoc",                 "documents", "na",                "na"),
    ("M6Doc",                    "documents", "na",                "na"),
    ("flickr30k",                "general",   "na",                "na"),
    ("ms-coco-unique",           "general",   "na",                "na"),
    ("open-image-v7",            "general",   "na",                "na"),
    ("caltech",                  "general",   "na",                "na"),
    ("dtd-texture",              "general",   "na",                "na"),
    ("wikiart",                  "art",       "na",                "na"),
    ("food101",                  "food",      "na",                "na"),
    ("foodseg",                  "food",      "na",                "na"),
    ("nepali-food",              "food",      "na",                "na"),
    ("fruits-vegetables",        "food",      "na",                "na"),
    ("birds-525",                "animals",   "na",                "na"),
    ("cub-200",                  "animals",   "na",                "na"),
    ("animal-10",                "animals",   "na",                "na"),
    ("animal-90",                "animals",   "na",                "na"),
    ("animalweb",                "animals",   "na",                "na"),
    ("sea-animals",              "animals",   "na",                "na"),
    ("47-plant",                 "animals",   "na",                "na"),
    ("oxford-flower",            "general",   "na",                "na"),
    ("60k-car",                  "general",   "na",                "na"),
    ("Shooter-real",             "general",   "na",                "na"),
    ("fashionpedia",             "general",   "na",                "na"),
    ("megalith-10m",             "scenes",    "na",                "na"),
    ("eidon-image",              "general",   "na",                "na"),
    ("cosyn-400k",               "documents", "na",                "na"),
    ("retrievatar",              "general",   "na",                "na"),
    ("medvision",                "medical",   "na",                "na"),
    ("pubmedvision",             "medical",   "na",                "na"),
    ("MMMG",                     "general",   "na",                "na"),
    ("mmmu",                     "general",   "na",                "na"),
    ("OpenScene",                "scenes",    "na",                "na"),
    ("bdd100k",                  "driving",   "na",                "na"),
    ("labelme",                  "general",   "na",                "na"),
    ("human-action",             "general",   "na",                "na"),
    ("v14-vil100",               "general",   "na",                "na"),
    ("receipts-i2i",             "receipts",  "diffusion_unet",    "inpaint"),
    ("nepali-currency",          "documents", "na",                "na"),
]


def _lookup(dataset_name: str) -> tuple[str, str, str]:
    for substr, domain, gft, dt in TAXONOMY:
        if substr.lower() in dataset_name.lower():
            return domain, gft, dt
    return "general", "unknown", "unknown"


def add_taxonomy_columns(df: pd.DataFrame) -> pd.DataFrame:
    results = df["dataset"].map(_lookup)
    df = df.copy()
    df["domain"] = results.map(lambda x: x[0])
    df["generator_family_type"] = results.map(lambda x: x[1])
    df["deepfake_type"] = results.map(lambda x: x[2])
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Add B.2.9 taxonomy columns to a manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()
    df = read_table(args.manifest)
    df = add_taxonomy_columns(df)
    write_parquet(df, args.output)
    by_domain = df.groupby("domain").size().to_dict()
    by_gft = df.groupby("generator_family_type").size().to_dict()
    if args.summary:
        write_json(args.summary, {
            "status": "pass",
            "input_rows": int(len(df)),
            "by_domain": by_domain,
            "by_generator_family_type": by_gft,
        })
    print(f"wrote {args.output} ({len(df)} rows)")
    for k, v in sorted(by_domain.items(), key=lambda x: -x[1]):
        print(f"  {k:<15} {v:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
