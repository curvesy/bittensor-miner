 6. Build B.2.9 Manifest On Rental

    bash scripts/build_b29_manifest.sh

    Expected:

    train_per_class : 16000
    total train ≈ 32000
    gas_fraction : 0.30
    holdout_week : 2026W19
    Manifest written: artifacts/manifests/block_b29_balanced_splits.parquet

    7. Verify Data Paths

    bash scripts/verify_b29_data.sh

    Good result:

    VERIFY OK — all sampled paths resolve.

    If it fails, stop. Do not train.

    For stricter check:

    STRICT_FULL=1 bash scripts/verify_b29_data.sh

    8. Run End-To-End Smoke

    bash scripts/f2_smoke_chain.sh

    This tests:

    verify data
    1-epoch tiny training
    resolution sweep
    selected_candidate.json
    LoRA export
    package preflight
    optional GASBench debug

    Good result:

    SMOKE CHAIN PASSED

    If it fails, stop.

    9. Start Real F.2 Training

    bash scripts/train_image.sh

    Expected outputs:

    runs/experiments/f2_dinov3l_rslora_r32/train_report.json
    runs/experiments/f2_dinov3l_rslora_r32/best_lora.safetensors
    runs/experiments/f2_dinov3l_rslora_r32/best_calibrated_lora.safetensors
    runs/experiments/f2_dinov3l_rslora_r32/ema_lora.safetensors
    runs/experiments/f2_dinov3l_rslora_r32/bema_lora.safetensors
    runs/experiments/f2_dinov3l_rslora_r32/swa_lora.safetensors

    10. Sweep Checkpoints And Resolutions

    bash scripts/sweep_resolutions.sh runs/experiments/f2_dinov3l_rslora_r32

    This picks best among:

    raw / best_calibrated / ema / bema / swa
    384 / 448 / 512
    fresh T+bias+alpha calibration

    Required output:

    runs/experiments/f2_dinov3l_rslora_r32/selected_candidate.json

    11. Export Package

    bash scripts/export_lora_package.sh runs/experiments/f2_dinov3l_rslora_r32

    Required output:

    runs/experiments/f2_dinov3l_rslora_r32/package/

    Export must pass parity. If it fails, do not submit.

    12. Preflight Package

    bash scripts/preflight_image.sh runs/experiments/f2_dinov3l_rslora_r32/package

    13. GASBench Debug

    bash scripts/run_gasbench_image.sh runs/experiments/f2_dinov3l_rslora_r32/package --debug

    14. GASBench Small

    bash scripts/run_gasbench_image.sh runs/experiments/f2_dinov3l_rslora_r32/package --small

    Compare to current champion:

    SN34  = 0.8723
    Brier = 0.0296
    Acc   = 96.2%
    MCC   = 0.924

    Only continue if it improves or is close with better slice behavior.
