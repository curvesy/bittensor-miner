# Tier 0 GAS-Station Images Data Card

## Source
Dataset: `gasstation/gs-images-v3`

Local cache: `sn34_discriminator/.local_data/sn34/gasbench_cache/datasets/gasstation-generated-images`

Current indexed week: `2026W17`

Current indexed samples: `58`

## Role
This is Tier 0 freshness data. It is used to prove the data manifest pipeline now and later becomes a high-weight training and validation source.

The first aggressive training mix should target roughly 30 percent Tier 0 freshness, but this is a tuning target, not a documented validator weighting.

## Label Policy
Original media type: `synthetic`

Binary label: `1`

Semisynthetic data remains analytically separate when present, but maps to binary label `1`.

## Manifest Artifacts
Raw manifest: `artifacts/manifests/tier0_gasstation_images_manifest.parquet`

Deduped manifest: `artifacts/manifests/tier0_gasstation_images_manifest_deduped.parquet`

Provenance manifest: `artifacts/manifests/tier0_gasstation_images_manifest_provenance.parquet`

Sample manifest: `artifacts/manifests/tier0_gasstation_images_sample.parquet`

## Current Coverage
Generator metadata is preserved from GASBench `sample_metadata.json` when available.

Current cached generator models include `Flux.2`, `DeepFloyd/IF`, `THUDM/CogView4-6B`, `black-forest-labs/FLUX.1-dev`, `deepseek-ai/Janus-Pro-7B`, and other GAS-Station sources.

## Dedupe Policy
Exact SHA256 is computed for every local image.

pHash is computed for every local image.

No raw files are deleted by the dedupe step.

Deduplication fields are used to prevent train-validation leakage.

## Provenance Policy
C2PA extraction is offline-only.

Submitted `model.py` must never import C2PA libraries.

Missing C2PA metadata is not an error.

## Limitations
The current cache is only a small debug cache. It is enough to validate the pipeline, not enough for real training.

Before serious DINO training, run larger GASBench downloads and rebuild this manifest.
