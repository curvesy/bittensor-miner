  Best Hints To Give The Other Agent

  1. Build BitMind like a reproducible model factory, not a notebook.
     Roadwork’s strongest idea is the full pipeline shape: config -> preflight
     -> smoke -> LP -> PEFT -> soup -> calibration -> export -> registry. For
     SN34, copy that discipline:
     manifest -> leakage/dedup -> frozen probe -> LoRA -> calibration -> package
     -> gasbench -> registry.
  2. Start with package mechanics before training.
     Your bitemind.md is correct here. First make a tiny V0 package pass
     gasbench --debug. Do not waste GPU until packaging, imports, logits shape,
     model loading, and benchmark execution are proven.
  3. Use DINOv3 frozen features as the sanity baseline.
     If frozen DINOv3 + linear probe is weak, LoRA will not magically fix
     everything. If frozen probe is strong, LoRA should be short, cool, and
     carefully regularized. This lesson came directly from roadwork: LP was
     competitive, and over-aggressive stage1 made things worse.
  4. Use LoRA first, not full fine-tune.
     The 2026 image forensics direction supports this. The recent DINOv3 image-
     forensics paper reports DINOv3 + LoRA as a strong baseline and says LoRA b
     eat full fine-tuning in their setup, with far fewer trainable params. Sour
     ce: DINOv3 image forensics paper summary
     (https://papers.cool/arxiv/2604.16083). Hugging Face PEFT also supports mo
     dern LoRA variants like rsLoRA and DoRA directly. Source: Hugging Face PEFT
     LoRA docs (https://huggingface.co/docs/peft/developer_guides/lora).
  5. Do not use rsLoRA casually.
     Same issue as roadwork: rsLoRA changes scaling from alpha / r to alpha /
     sqrt(r). If r=64, alpha=64, normal LoRA scale is 1, but rsLoRA scale is 8.
     For BitMind, if you use rsLoRA, set alpha deliberately, often alpha=8 or 16
     for r=64, not blindly 64.
  6. Calibration matters more for SN34 than raw accuracy.
     The plan’s Brier-aware training/calibration is right. For BitMind, add:
     Brier score, ECE, threshold sweep, temperature scaling, and benchmark-
     aligned score. Roadwork’s metrics.py, calibration pipeline, and threshold
     sweep are a good pattern.
  7. Build dedup/leakage gates early.
     Roadwork has exact hash, sequence, and temporal leakage checks. For
     BitMind, adapt that to:
     sha256, phash, dataset source, generator model, generator hotkey, prompt/
     hash if available, HF revision, and time/week bucket. If public synthetic
     datasets leak into benchmark-like validation, numbers lie.
  8. Make distortion robustness a first-class validation axis.
     SN34 fake detection will be attacked by resize, JPEG, crop, blur,
     screenshots, social-media recompression, and video frame extraction. Your
     plan’s 4-level distortion curriculum is good. Add benchmark slices:
     clean, jpeg, resize, blur, crop, low-res, screenshot, mixed.
  9. Use model soup / multi-seed later, not first.
     Roadwork has soup logic. For BitMind, use it after one recipe is stable:
     train 3 seeds of the same DINOv3 LoRA config, calibrate each, then average
     logits or soup adapters if package constraints allow.
  10. Keep runtime/package budget visible.
     BitMind is not just leaderboard training. The submitted package must run
     inside constraints. For every model, record:
     package size, load time, inference latency, GPU/CPU memory, allowed
     imports, GASBench score, and on-chain perf.

  What I Would Tell The Other Agent To Build First

  The first serious BitMind version should be:

  - image_v0_package_smoke: tiny model, package-only, passes gasbench --debug.
  - image_v1_dinov3_frozen_probe: frozen DINOv3-Large features + linear/MLP
    head.
  - image_v2_dinov3_lora: DINOv3-Large + LoRA on attention/MLP linear layers.
  - image_v2_calibrated: same model with temperature/Brier/ECE calibration.
  - image_v3_two_expert: DINOv3 normal-res expert + high-res/distortion expert.
  - image_v4_hedge: DINOv3 route + optional CLIP/MetaCLIP route if runtime
    allows.

  Roadwork Patterns Worth Copying

  - Typed config schemas, not loose YAML.
  - config-check command before GPU training.
  - gpu-smoke command before serious runs.
  - Sentinels like stage1_complete.json, pipeline_complete.json.
  - Run registry and artifact registry.
  - Exact manifest hash in every export.
  - Calibration and final test as separate post-training stages.
  - Hard-negative mining after first real benchmark.
  - Export validation before any push.

  Roadwork Patterns To Avoid Copying Blindly

  - Do not use long 60-epoch PEFT runs by default.
  - Do not keep a long high-LR WSD plateau unless logs prove it helps.
  - Do not add rsLoRA without alpha math.
  - Do not compare only accuracy on imbalanced data.
  - Do not let TTA/ensembles make inference too slow for SN34 package
    constraints.

  The best short message to your other agent is:

  Use roadwork_classifier_v1 as the production ML template, not as model code.
  For SN34, build package mechanics first, then manifest/dedup/leakage, then
  frozen DINOv3 probe, then short/cool DINOv3 LoRA, then calibration, then
  GASBench registry. Prioritize Brier/ECE/GASBench score over plain accuracy.
  Use rsLoRA/DoRA only as controlled follow-up experiments, with correct alpha
  scaling and package latency measured.
