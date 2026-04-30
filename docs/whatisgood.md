ood Ideas To Keep
  The best ideas from the start docs:

  - FGTS / Fisher token selection: worth adding as the next architecture A/B. It is aligned with DINOv3 patch-token evidence and could improve or simplify mil_topk. Source:
    arXiv:2511.22471.
  - PMM / realistic degradation augmentation: worth adding later, but only after multi-slice validation. It should be JPEG/resize/blur/noise/social-media-like, not random heavy
    augmentation. Source: arXiv:2506.05119.
  - Simplicity Prevails warning: important. It says frozen VFM features are very strong and complex PEFT can overfit. For us, this means do not jump to LoRA until LayerNorm winner
    passes slices/LOGO. Source: arXiv:2602.01738.
  - PE-CLIP / MetaCLIP2 alternative backbone: good Block F/F+ branch, not immediate. It may decorrelate errors from DINOv3.
  - GAN/diffusion/flow-family audit: good B.2 improvement. Add generator_family_type later so sampler/replay does not overfit old GAN/face-swap artifacts.
  - Replay / old+new data mixing: good Block I rule. Do not train only newest GAS weeks.
  - T²A / test-time adaptation: interesting but dangerous for submitted package determinism. Keep as research only, not first package. Source: IJCAI 2025 arXiv:2505.18787.

  Ideas To Defer
  These are not wrong, but not next:

  - LoRA r=32 / alpha=64: Block F only. It won in a robust deepfake setting, but LoRA can overfit and package/runtime risk is higher.
  - Dynamic resolution: Block F or debug branch only. Our locked local path is still 288+squish.
  - Deep supervision / SCL / drop path: good LoRA/full-FT guards, not needed before validating the LayerNorm winner.
  - Horizontal flip TTA / multi-view TTA: useful ceiling test, but not package default unless runtime and parity pass.
  - Rank-based calibration: useful for ensembles, not needed for current single-model package.