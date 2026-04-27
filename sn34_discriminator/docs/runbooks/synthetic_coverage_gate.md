# Synthetic Coverage Gate

## Current Status

The current proof dataset is valid for local pipeline testing only.

It is not valid for a serious SN34 push.

Current proof split:

- `1000` real samples from `flickr30k`
- `944` semisynthetic samples from `face-swap`
- `56` synthetic samples from GAS-Station
- `0` broad non-GAS pure synthetic samples

Current issue:

- The binary positive class is mostly face-swap semisynthetic.
- Pure generator diversity is too low.
- GAS-Station coverage is too small.

## Allowed Use

This split can be used for:

- local DINO code proof
- local metric proof
- local calibration proof
- local package proof
- local GPU smoke testing

## Blocked Use

This split must not be used for:

- mainnet push
- final model selection
- serious DINOv3-L fine-tuning
- claims about broad generator generalization

## Minimum Before Serious Training

Before serious training, build a broader image dataset with at least:

- `>= 5000` real images
- `>= 5000` pure synthetic images
- `>= 1000` semisynthetic or hard-case images
- `>= 5` synthetic generator families
- `>= 2` GAS-Station weeks when available
- no train/validation/calibration leakage by SHA256
- no train/validation/calibration leakage by pHash

Preferred synthetic sources:

- `gasstation/gs-images-v3`
- `bitmind/klingai-images`
- `bitmind/FakeClue` targeted subsets
- `Rapidata/bananamark-dataset`
- selected small files from `bitmind/ideogram-27k` only if file size is controlled

Avoid:

- unbounded full archive download from `bitmind/ideogram-27k`
- accidental 10GB+ temporary downloads for small proof runs
- training on one generator family
- calibration splits without both real and synthetic labels

## Push Gate

No package should be pushed unless the candidate model card links to a data report proving this gate passed.
