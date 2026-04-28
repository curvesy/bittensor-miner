y “high resolution is free.” Say:

  High resolution is allowed but must pass GASBench batched inference, calibration, and SN34 gates.
  Training GPU size does not remove validator/package inference constraints.

  Resolution Policy
  Add a new C.2 item before training:

  C.2 Resolution Sweep
  Evaluate 288, 384, 448, and optionally 512.
  Do not use 488; use patch-size-clean multiples of 16.
  Each resolution gets its own calibration.
  Accept higher resolution only if SN34 improves, Brier/ECE do not regress, batch-32 GASBench inference is stable, and runtime margin remains
  >=25%.
  Default target: 384.
  Aggressive target: 448.
  512 is a specialist branch, not default first package.

  Why This Matters
  Add this note:

  GASBench default image batch size is 32. It records inference_time_ms and batch_inference_time_ms. There is no visible hard ban on 448/512, but
  slow/OOM packages are unsafe. The 300s timeout is only for prefetch queue wait, not a model runtime allowance.

  C.2 Model Upgrades
  Change C.2 from basic frozen-probe upgrade to:

  C.2 local-global robust single-expert path

  Add these in order:

  1. Resolution sweep evaluator: 288/384/448/512, calibrated per resolution.
  2. Hierarchical augmentation: L1 clean, L2 mild, L3 moderate, L4 heavy; prioritize JPEG, blur, resize/downscale-upscale, noise, brightness/
     contrast/color.
  3. Forensic loss: focal + Brier. Test gamma 1.0/1.5/2.0; do not hardcode gamma 2.0 as always best.
  4. Pairwise AUC loss: optional only, auc_weight <= 0.05, reject if Brier/SN34 worsens.
  5. Family-diverse hard sampler: upweight failure buckets while preserving generator-family diversity.
  6. MAC head first: CLS + REG tokens + mean patch token.
  7. MIL top-k patch head second: patch logits, top-k suspicious patches, image-level aggregation.
  8. GenD LayerNorm-only: cheap local branch; tune LN + head, freeze rest.
  9. Effort orthogonal SVD: real but complex; add after GenD, not blocking first C.2 candidate.
  10. SWA/EMA: optional stabilizer; keep only if calibrated SN34 improves.

  Focal Loss Policy
  Replace “use gamma=2.0” with:

  Run gamma sweep: 1.0, 1.5, 2.0.
  Default trial: gamma=2.0, alpha=0.5, label_smoothing=0.05, brier_weight=0.25.
  Winner chosen by calibrated SN34, not AUC or accuracy.
  If gamma=2.0 worsens Brier/ECE, fall back to gamma=1.5 or CE+Brier.

  High-Res Training Policy
  Add:

  High-res full fine-tuning is allowed on rented GPU later, but final package resolution is selected by GASBench runtime + calibrated SN34.
  Do not assume rented H100/B200 speed equals validator speed.

  Package Policy
  Add:

  Package must emit raw [B,2] logits, not probabilities.
  Calibration must be folded/embedded for the selected inference resolution.
  Resolution change requires re-running train-package parity and logit calibration.

  Immediate Next Coding Order
  Use this exact order:

  1. Add evaluation/resolution_sweep.py.
  2. Add training/augmentations.py.
  3. Wire --loss forensic, --focal-gamma, --focal-alpha, --brier-weight.
  4. Add optional --auc-weight.
  5. Add data/hard_bucket_sampler.py with generator-family balancing.
  6. Extend models/dinov3_binary.py with head_mode={cls,mean_patch,mac,mil_topk}.
  7. Add --tuning-mode={frozen,layernorm}.
  8. Add SWA/EMA utility.
  9. Defer Effort until the above passes.

  Do Not Add Yet
  Do not add these as blocking steps now:

  multi-expert ensemble
  DINOv3-7B
  512 default package
  Effort as required path
  MLLM detector
  NPR branch
  mainnet/testnet push

o expand)                   
                                                   
● I verified everything by direct web search. Most agent claims hold up, but two need adjustment. Below is the complete update package — copy each
   block into plan_remaining.md exactly where indicated. No implementation, just the doc edits.                                                   
                                                                                                                                                  
  ---                                                                                                                                             
  A. What 2026 web verification confirmed (and what it changed)                                                                                   
                                                                                                                                                  
  ┌──────────────────────────────────┬─────────────────────────────────────────────────────────┬─────────────────────────────────────────────┐    
  │           Agent claim            │                     Verified status                     │                   Action                    │    
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │ NTIRE 2026: 108,750 real +       │                                                         │                                             │
  │ 185,750 generated, 42            │ Confirmed (arXiv 2604.11487)                            │ Cite paper ID in plan                       │
  │ generators, 36 transformations   │                                                         │                                             │
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │ NTIRE eval = ROC AUC, not SN34   │ Confirmed                                               │ Add caveat to plan: NTIRE-optimal ≠         │
  │                                  │                                                         │ SN34-optimal                                │
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │ LOGER paper = arXiv 2604.03558,  │ Confirmed. Global = heterogeneous VFM at multi-res;     │                                             │
  │ 2nd place NTIRE 2026             │ Local = MIL top-k + dual supervision; logit-space       │ Cite + adopt MIL recipe                     │
  │                                  │ fusion. Full ensemble = 0.8901 AUC                      │                                             │
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │ GenD = arXiv 2508.06248,         │ Confirmed, WACV 2026 (not "2508 dated paper")           │ Update citation                             │
  │ LayerNorm-only, 0.03% params     │                                                         │                                             │
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │ GenD's headline result depends   │                                                         │ NEW caveat for plan: BitMind has unpaired   │
  │ on paired real-fake from same    │ Confirmed by paper                                      │ generators, so GenD may underperform vs     │
  │ source video                     │                                                         │ paper claims. Treat as branch experiment,   │
  │                                  │                                                         │ not silver bullet                           │
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │ Effort = arXiv 2411.15633, ICML  │                                                         │                                             │
  │ 2025 Oral, SVD orthogonal,       │ Confirmed. Plug-and-play into ViT/CLIP                  │ Cite + keep as later C.2 experiment         │
  │ ~0.19M params                    │                                                         │                                             │
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │ DINOv3 = 4 register tokens for   │ Confirmed                                               │ Use in MAC head                             │
  │ background outlier absorption    │                                                         │                                             │
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │                                  │ Partially supported. New paper arXiv 2511.22471         │                                             │
  │ MAC head = CLS+REG+mean(patch)   │ ("Rethinking Cross-Generator Image Forgery Detection    │ Add patch-only and patch-attention heads as │
  │                                  │ through DINOv3") says authenticity cues are in patch    │  alternative, not just MAC                  │
  │                                  │ tokens, not in CLS/register summary tokens              │                                             │
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │ HEDGE                            │ Not found in clean form                                 │ Drop reference; keep MetaCLIP2 idea behind  │
  │                                  │                                                         │ a guard                                     │
  ├──────────────────────────────────┼─────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
  │ ScaleDF (diversity > raw count)  │ Found general support, no canonical paper               │ Keep idea, drop name                        │
  └──────────────────────────────────┴─────────────────────────────────────────────────────────┴─────────────────────────────────────────────┘

  Two new things from verification the agent did not mention but matter:
  1. arXiv 2511.22471 (DINOv3 cross-generator): patch tokens carry the signal, not CLS. → adds urgency to the MIL/patch head over MAC.
  2. DINOv3-Huge single model with plain CE = 99.4% on HydraFake. → simple beats complex when backbone is right; don't over-engineer C.2.

  ---
  B. Edits to apply to docs/plan_remaining.md

  Edit 1 — Add new section after §0 (line 68), before §1

  ## 0.5 Verified 2026 References

  These are the papers/methods this plan depends on. All verified by URL on 2026-04-29.

  - NTIRE 2026 challenge dataset and rules: arXiv 2604.11487. 108,750 real + 185,750 generated images, 42 generators, 36 transformations.
  Evaluation metric is ROC AUC, not SN34.
  - LOGER (NTIRE 2026 2nd place): arXiv 2604.03558. Global = heterogeneous VFM backbones at multi-resolution. Local = MIL top-k patch aggregation
  with dual-level supervision. Logit-space fusion. Full 5-model ensemble = 0.8901 AUC.
  - GenD (WACV 2026): arXiv 2508.06248. LayerNorm-only fine-tune, 0.03% trainable params, L2-normalized hyperspherical features, metric learning.
  Code: github.com/yermandy/GenD. Caveat: GenD's headline generalization result requires paired real-fake training data from the same source.
  BitMind candidate data is unpaired across generators, so expect a smaller lift than the paper reports.
  - Effort (ICML 2025 Oral): arXiv 2411.15633. SVD orthogonal subspace decomposition, ~0.19M tunable params. Code:
  github.com/YZY-stack/Effort-AIGI-Detection. Plug-and-play into any ViT/CLIP.
  - DINOv3 register tokens: 4 prepended register tokens absorb background outliers and stabilize dense maps.
  - DINOv3 patch-token signal (arXiv 2511.22471): authenticity cues in cross-generator forgery detection live in patch tokens, not concentrated in
   CLS or register summary tokens. This biases head design toward patch-aware aggregation, not CLS-only.

  Important framing rule:
  NTIRE 2026 papers optimize ROC AUC. BitMind SN34 = sqrt(MCC_norm^1.2 × Brier_norm^1.8) and is calibration-heavy. A method that lifts AUC may
  regress Brier and lose SN34. Every borrowed recipe must be re-gated by calibrated SN34, not by the source paper's metric.

  Edit 2 — Replace §6 Block C.2 entirely (lines 433–626)

  This is the biggest change. Replace with:

  ## 6. Block C.2: Stronger Local Candidate

  Goal:
  Beat DINOv3-L frozen probe SN34 0.817339 with a candidate worth packaging.

  Execution rule (sequential greedy):
  Each sub-stage runs a small experiment set, picks a winner by calibrated SN34 on the size-safe candidate split, then freezes that axis. Later
  stages do not re-search prior axes. Total target: ≤ 20 candidate runs across all C.2 stages, not a combinatorial sweep.

  Train↔package rule:
  Any change to resolution, head mode, or tuning mode invalidates train-package parity. Re-run validate_train_package_parity.py before that
  candidate moves into Block D.

  Calibration rule:
  Calibration is per-(resolution, head, tuning_mode) triple. A calibrator fitted at 224 frozen-CLS does not apply to 384 MAC-LayerNorm.

  ### C.2.0 Resolution Sweep (do first, cheapest gate)

  Task:
  - Add `sn34_discriminator/src/sn34disc/evaluation/resolution_sweep.py`.
  - Use the locked frozen-CLS DINOv3-L baseline weights from §15.
  - Evaluate on size-safe candidate validation at 224, 288, 384, 448 only.
  - Use patch-clean multiples of 16; do not use 488 or any non-multiple of 16.
  - Re-fit calibrator per resolution on the calibration split.
  - Measure both calibrated SN34 and per-batch inference time on local GPU.
  - For any resolution that wins on SN34, also run gasbench --debug end-to-end and capture batch_inference_time_ms and inference_time_ms.

  Acceptance:
  - Report compares calibrated SN34, Brier, ECE, real FPR, synthetic FNR, semisynthetic FNR per resolution.
  - A resolution is locked only if all of: calibrated SN34 strictly improves over 224 baseline, Brier does not regress by more than 0.005, runtime
   margin on gasbench --debug ≥ 25 percent of timeout.
  - Default expected winner: 384. Aggressive: 448. 512 is not in the sweep because ViT/16 token count grows quadratically and validator runtime is
   unknown.

  ### C.2.1 Forensic Loss with γ Sweep

  Task:
  - Update `train_frozen_probe.py` (or split out `train_image.py`).
  - Add `--loss {ce_brier, forensic}`, `--focal-gamma`, `--focal-alpha`, `--label-smoothing`, `--brier-weight`, optional `--auc-weight`.
  - Sweep γ ∈ {1.0, 1.5, 2.0} at α=0.5, label_smoothing=0.05, brier_weight=0.25.
  - Do not hardcode γ=2.0. Pick by calibrated SN34, not accuracy or AUC.
  - AUC surrogate is optional only; auc_weight ≤ 0.05; reject if Brier or SN34 worsens.

  Acceptance:
  - Train report records loss type and all loss parameters.
  - A loss config is locked only if calibrated SN34 strictly improves over CE+Brier baseline.
  - If γ=2.0 wins on AUC but loses on calibrated SN34, reject γ=2.0 and use γ=1.5 or CE+Brier.

  ### C.2.2 Hierarchical Robust Augmentation

  Task:
  - Add `sn34_discriminator/src/sn34disc/training/augmentations.py` using `torchvision.transforms.v2`.
  - L1 clean: resize+center-crop only.
  - L2 mild: JPEG q=85, blur σ ≤ 1.0, ±10% brightness/contrast/color.
  - L3 moderate: JPEG q=70, blur σ ≤ 2.0, downscale 0.5x → upscale, mild noise.
  - L4 heavy: JPEG q=50, noise σ=0.05, color jitter ±20%, elastic-light geometry.
  - Train at L2 default; calibrate on clean (L1).
  - For evaluation, build the val_distorted slice in B.2.6 from L2/L3/L4 mix.
  - Use `torchvision.transforms.v2.JPEG` for codec fidelity, do not invent a JPEG path.

  Acceptance:
  - Train report records augmentation policy version and per-level probabilities.
  - L2/L3/L4 must improve val_distorted SN34 without regressing val_static SN34 by more than 0.03.
  - Augmentation is disabled for calibration fitting.

  ### C.2.3 Hard-Bucket Sampler with Family Diversity

  Task:
  - Add `sn34_discriminator/src/sn34disc/data/hard_bucket_sampler.py`.
  - Read failure parquet from current best DINOv3-L run.
  - Compute per-row weight = base_uniform_over_families × bucket_oversample_factor.
  - Buckets: GAS-Station false negatives (especially 2026W15), face-swap semisynthetic false negatives, FaceDisguiseDB false-positive real,
  FakeClue-style misses.
  - Cap any single generator-family at 25 percent of any batch.
  - Cap any single dataset at 30 percent of any batch.
  - Keep class balance within ±5 percent of 50/50 real/positive.

  Acceptance:
  - Sampler report shows before/after bucket weights and per-family batch share.
  - Train uses sampler. A/B vs uniform sampling on locked res+loss; lock winner by calibrated SN34.
  - No family appears in more than 25 percent of any batch.

  ### C.2.4 Head Mode A/B (CLS → MAC → MIL top-k)

  Task:
  - Extend `models/dinov3_binary.py` with `head_mode={cls, mean_patch, mac, patch_attn, mil_topk}`.
  - MAC: concat(CLS, mean(register_tokens), mean(patch_tokens)) → LayerNorm → Linear(D' → 2).
  - patch_attn: learned 1-layer attention pooling over patch tokens, then concat with CLS → Linear.
  - mil_topk: per-patch logits via Linear(D → 2) shared head, take top-k patches by P(synthetic), aggregate by mean(top-k logit). Fuse with CLS
  logit via learned 2-element softmax. Use k = max(8, ceil(0.1 × N_patches)). At 224 N=196 → k=20; at 384 N=576 → k=58; at 448 N=784 → k=78.
  - Per arXiv 2511.22471, patch-aware heads (mil_topk, patch_attn) are expected to outperform CLS-only on cross-generator slices. Test this
  empirically; do not assume.

  A/B order:
  - Run cls (baseline) → mac → mil_topk on locked res+loss+sampler.
  - Optional: patch_attn if mac and mil_topk both improve, as a second-order check.
  - Lock winner by calibrated SN34 + face-swap FNR jointly. If MAC wins SN34 but mil_topk wins face-swap by ≥ 5 percentage points, prefer
  mil_topk.

  Acceptance:
  - Each head reports calibrated SN34, Brier, ECE, face-swap FNR, GAS-Station FNR.
  - The winning head is the one that beats CLS-only on calibrated SN34 with no critical-bucket regression > 5 pp.

  ### C.2.5 GenD LayerNorm-Only Tuning Branch

  Task:
  - Add `--tuning-mode={frozen, layernorm, frozen_with_metric_head}`.
  - LayerNorm mode:
    - Freeze every parameter in the backbone via `param.requires_grad_(False)`.
    - Iterate named parameters; unfreeze only those whose name matches `.layernorm`, `.norm1`, `.norm2`, `.norm`, or `.ln_*` (DINOv3 module
  naming).
    - Do not use peft. Do unfreezing manually so submitted package code never imports peft.
    - L2-normalize the pooled feature before the classifier.
    - Optional metric loss: ArcFace-style margin or supervised contrastive (InfoNCE) on the L2-normalized feature, in addition to forensic loss.
  Treat as ablation only.
  - Keep trainable parameter count tiny; report percentage of trainable parameters in train report.

  Caveat to honor:
  GenD's WACV 2026 results depend on paired real-fake training samples from the same source. BitMind data is unpaired across generators. Expect a
  smaller lift than the paper reports, especially on cross-generator generalization. Do not block C.2 on GenD outperforming frozen-probe.

  Acceptance:
  - Trainable parameter count and percentage logged.
  - Frozen vs LayerNorm A/B at locked res+loss+sampler+head; lock winner by calibrated SN34.
  - LayerNorm winner must not regress real FPR above 4 percent.

  ### C.2.6 Optional: Effort SVD Branch (deferred)

  Do not block C.2 on Effort. Implement only if C.2.0–C.2.5 produce a candidate and there is local time before Block D.

  Task (if attempted):
  - Add `--tuning-mode=orthogonal_svd` from arXiv 2411.15633 reference repo recipe.
  - Decompose the final classifier weight via SVD; freeze principal components, train residual components.
  - Trainable params target ≈ 0.2M.

  Acceptance:
  - Compared against LayerNorm winner; lock only if calibrated SN34 strictly improves and Brier does not regress.

  ### C.2.7 SWA / EMA Optional Stabilizer

  Task:
  - Use `torch.optim.swa_utils` or simple checkpoint averaging across last 3–5 epochs.

  Acceptance:
  - Accept only if calibrated SN34 and Brier both stay equal or improve.
  - Reject otherwise; do not force SWA into the candidate.

  ### C.2.8 Final Candidate V2 Training

  Task:
  - Train DINOv3-L candidate v2 on the size-safe split with all locked stages: res, loss, sampler, head, tuning, optional SWA.
  - 3 epochs default. Batch size ≤ 4 on RTX 3070 Laptop GPU. Larger batches deferred to Block F.
  - Log to MLflow if A.1.5 is complete.
  - Record: manifest path, manifest sha256, code git commit, locked configuration triple.

  Acceptance:
  - Calibrated val SN34 ≥ 0.85 on size-safe candidate validation.
  - Failure-bucket report produced.
  - Train↔package parity re-run and passes at locked resolution.

  ### C.2.9 Multi-Slice Validation (use slices from B.2.6)

  Task:
  - Evaluate candidate v2 on every slice: val_static, val_gas_recent, val_gas_old, val_semisynthetic, val_distorted, val_faces, val_documents,
  val_low_quality.
  - Report SN34, MCC, Brier, ECE, real FPR, synthetic FNR, semisynthetic FNR per slice.

  Per-slice numerical thresholds (must all hold):
  - val_static SN34 ≥ baseline 0.817
  - val_gas_recent SN34 ≥ baseline val_gas_recent score (no regression)
  - val_semisynthetic SN34 ≥ baseline − 0.03
  - face-swap FNR ≤ 20 percent (baseline DINOv3-L is 25 percent; this is a strict improvement)
  - GAS-Station FNR ≤ 5 percent (baseline misses 18, mostly 2026W15)
  - FaceDisguiseDB FPR ≤ 3 percent (baseline 11 misses)
  - real FPR overall ≤ 4 percent

  ### C.2.10 Leave-One-Generator-Out

  Task:
  - Add `sn34_discriminator/src/sn34disc/evaluation/leave_one_generator_out.py`.
  - Generator family hold-out list (run all five at minimum):
    - gasstation
    - sd-family (sd1.5/sd2/sdxl/sd3)
    - flux
    - midjourney/journeydb
    - face-swap
  - For each: train without that family, evaluate on it, report worst-family calibrated SN34.

  Acceptance:
  - Worst-family SN34 ≥ 0.65 absolute, or ≥ baseline LOGO − 0.05, whichever is higher.
  - Worst family drives the next hard-bucket cycle.

  ### C.2.11 Calibration Gate

  Task:
  - Fit per-(resolution, head, tuning_mode) calibrator on balanced calibration split.
  - Compare temperature-only vs temperature+bias.
  - Reject calibration if validation or any required slice SN34 regresses.

  Acceptance:
  - Brier improves and ECE improves on calibration split.
  - Calibrated SN34 does not regress materially.
  - Calibrator is foldable into the head per A.1.2 math: `W_new = W / T`, `b_new = (b + bias_calib) / T`.

  ### C.2 Exit Gate (all required, no exceptions)

  - Calibrated val SN34 ≥ 0.85 on size-safe candidate split.
  - All per-slice thresholds in C.2.9 satisfied.
  - LOGO worst-family SN34 ≥ 0.65.
  - Train↔package parity passes at locked resolution: fp32 ≤ 1e-3, bf16 ≤ 5e-3, prediction agreement = 1.0.
  - gasbench --debug runtime margin ≥ 25 percent at locked resolution.
  - Calibrator embedded or foldable into head.
  - Failure-bucket report produced and improved against DINOv3-L baseline on at least 2 of 3 (face-swap, GAS-Station, FaceDisguiseDB).

  If any gate fails, do not proceed to Block D. Iterate inside C.2 with a documented hypothesis.

  Edit 3 — Tighten §7 Block D (after line 643)

  Add the following inside D.2 acceptance:

  - Train↔package parity must run at the candidate's locked resolution from C.2.0, not at default 224.
  - A second parity run is required after calibrator folding to confirm the folded head still matches calibrated training logits within fp32 ≤
  1e-3, bf16 ≤ 5e-3.

  Add to D.3 acceptance:

  - Package manifest records: locked resolution, head mode, tuning mode, calibrator mode (folded_head | runtime_module), parity max_abs_diff fp32
  and bf16, golden logits sha256.

  Edit 4 — Tighten §8 Block E (around lines 691–740)

  Replace E.2 acceptance with:

  - gasbench --small SN34 ≥ 0.55.
  - Reported batch_inference_time_ms p95 ≤ 75 percent of small-mode timeout.
  - Brier on small ≤ local val Brier + 0.02.
  - Prediction-agreement check vs local validation on the same image hashes (where available) ≥ 0.95.

  Replace E.4 acceptance with:

  - gasbench --full SN34 ≥ 0.70.
  - |full_SN34 − local_val_SN34| ≤ 0.05.
  - Runtime margin ≥ 25 percent on every batch and on full-run total.
  - No silent dtype downgrade (bf16 stays bf16 end-to-end).

  Edit 5 — Tighten §9 Block F (lines 755–790)

  Move the FSDP2 line out of "Infrastructure tasks" up to "Required before renting" so it is a hard prerequisite. Replace the
  Required-before-renting list with:

  Required before renting:
  - Block A.1 passed.
  - Block B.2 passed or explicitly accepted.
  - Block C.2 produced a package-worthy candidate that passes the C.2 Exit Gate.
  - Block D package path passed.
  - Block E gasbench --small and --gasstation-only and --full all passed.
  - `sn34_discriminator/src/sn34disc/training/distributed.py` exists with a working FSDP2 scaffold using the 2026
  `torch.distributed.fsdp.fully_shard` API. The scaffold must run a 2-step toy backward pass on the local box without error before any rental is
  approved. (Local single-GPU runs do not need FSDP2 to execute, but the scaffold must exist and self-test.)

  Edit 6 — Replace §13 Immediate Next Checklist (lines 887–913) with this exact list

  ## 13. Immediate Next Checklist

  A.1 leftovers (only the unfinished bits):
  1. Wire calibrator embedding/folding in package export per A.1.2 math (`W_new = W / T`, `b_new = (b + bias_calib) / T`).
  2. Confirm size-safe split is the only split used by future C.2 runs (delete or move the older split path so it cannot be loaded by mistake).
  3. Add FSDP2 scaffold stub at `training/distributed.py` with a 2-step toy backward self-test. Defer real distributed work, but the file must
  exist and self-test pass.

  B.2 leftovers (data widening, can run in parallel to C.2.0):
  4. GAS-Station delta-pull report (B.2.1).
  5. Dataset failure audit CSV at `metadata/dataset_audit.csv` (B.2.5).
  6. Build validation slices at `data/build_validation_slices.py` (B.2.6).
  7. Add DVC tracking for parquet manifests; record manifest sha256 in every train report (B.2.7).

  C.2 sequential execution (each step locks before next):
  8. C.2.0 Resolution sweep evaluator. Lock resolution by calibrated SN34 and gasbench --debug runtime margin.
  9. C.2.1 Forensic loss γ-sweep. Lock loss config.
  10. C.2.2 Hierarchical augmentation L1-L4. Lock augmentation level.
  11. C.2.3 Hard-bucket sampler with family diversity. Lock sampler on/off.
  12. C.2.4 Head mode A/B (cls → mac → mil_topk; optional patch_attn). Lock head.
  13. C.2.5 GenD LayerNorm-only A/B. Lock tuning mode.
  14. C.2.7 SWA optional. Lock if it helps, drop if not.
  15. C.2.8 Train candidate v2 with all locked configs.
  16. C.2.9 Multi-slice validation against numerical thresholds.
  17. C.2.10 Leave-One-Generator-Out evaluation.
  18. C.2.11 Calibrate at locked (resolution, head, tuning_mode) and fold into head.

  Block D:
  19. Export packaged candidate at locked resolution with folded calibrator.
  20. Run package preflight (offline, fp32, bf16, golden logits, no-NaN/no-Inf).
  21. Run train↔package parity at locked resolution; second parity run after folding.
  22. ZIP and manifest with full resolution/head/tuning/calibrator metadata.

  Block E:
  23. gasbench --debug.
  24. gasbench --small.
  25. gasbench --gasstation-only.
  26. gasbench --full only if 23–25 are clean.

  Stop here:
  27. Stop and report. Do not rent GPU until user explicitly approves Block F based on this report.

  Edit 7 — Append to §14 What Not To Do (after line 932)

  Do not borrow a recipe from an NTIRE 2026 paper without re-gating by calibrated SN34. NTIRE optimizes ROC AUC; SN34 has Brier exponent 1.8.

  Do not assume MAC head is best because NTIRE used it. arXiv 2511.22471 says authenticity cues live in patch tokens, not summary tokens. Run mac
  vs mil_topk vs patch_attn before locking.

  Do not assume GenD will give its paper-claimed lift. GenD requires paired real-fake from same source video; BitMind data is unpaired across
  generators.

  Do not search the loss × head × tuning combinatorial space. Use sequential greedy with one locked axis at a time.

  Do not ship 488 or any non-multiple-of-16 resolution to a ViT/16 backbone.

  Do not skip per-resolution recalibration when changing resolution. Logit distributions shift; the old calibrator is wrong at the new resolution.

  Do not include peft in submitted package code, even when implementing LayerNorm-only or Effort. Do unfreezing manually with
  `requires_grad_(False)` and selective unfreeze.

  ---
  C. New small files the agent should also produce

  These are not new sections in the doc, but the agent will need to create them as it executes:

  1. sn34_discriminator/artifacts/reports/c2_0_resolution_sweep.json — per-resolution calibrated metrics + gasbench debug timing.
  2. sn34_discriminator/artifacts/reports/c2_1_loss_gamma_sweep.json — γ ∈ {1.0, 1.5, 2.0} with calibrated SN34.
  3. sn34_discriminator/artifacts/reports/c2_4_head_mode_ab.json — cls/mac/mil_topk comparison.
  4. sn34_discriminator/artifacts/reports/c2_5_tuning_mode_ab.json — frozen vs layernorm.
  5. sn34_discriminator/artifacts/reports/c2_10_logo_results.json — per family worst-case SN34.
  6. sn34_discriminator/artifacts/reports/dinov3_l_candidate_v2_multi_slice.json — final 8-slice gate.

  ---
  D. One-paragraph briefing to give your agent

  ▎ Apply the edits in the response titled "What 2026 web verification confirmed" to docs/plan_remaining.md exactly as written. Do not paraphrase.
  ▎  After applying, execute §13 in order. Stop after item 26 and write a status report. Do not start Block F. The C.2 stages are sequential
  ▎ greedy: lock the winner of each stage by calibrated SN34, then proceed. Do not run a combinatorial sweep. Hard rule: any change to resolution,
  ▎  head, or tuning mode invalidates train-package parity and must re-run validate_train_package_parity.py before proceeding. NTIRE 2026 papers
  ▎ optimize ROC AUC, but BitMind SN34 is calibration-heavy via Brier exponent 1.8 — if a borrowed recipe lifts AUC but regresses calibrated SN34,
  ▎  reject it.

  ---
  Sources

  - NTIRE 2026 Challenge on Robust AI-Generated Image Detection in the Wild (arXiv 2604.11487)
  - LOGER: Local–Global Ensemble for Robust Deepfake Detection in the Wild (arXiv 2604.03558)
  - GenD: Deepfake Detection that Generalizes Across Benchmarks (arXiv 2508.06248, WACV 2026)
  - GenD GitHub repository
  - Effort: Orthogonal Subspace Decomposition (arXiv 2411.15633, ICML 2025 Oral)
  - Effort GitHub repository
  - Rethinking Cross-Generator Image Forgery Detection through DINOv3 (arXiv 2511.22471)
  - DINOv3 Hugging Face docs
  - DINOv3 reference repo
  - NTIRE 2026 Workshop
