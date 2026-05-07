
──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• Code Audit Result
  The repo has a lot of the F.2 scaffold already, but it is not rental-ready yet. The main missing blocker is: we can train LoRA, but we cannot
  safely export/merge/package a LoRA winner yet.

  What exists:

  - train_lora.py exists with RSLoRA r32/alpha64 defaults, pairwise clean/distorted training, dynamic train resolutions, MAC-style head, gradient
    checkpointing, bf16, MLflow, EMA checkpointing.
  - distributed.py exists with FSDP2 fully_shard self-test.
  - B.2.9 taxonomy/data tooling exists.
  - F.1 alpha infrastructure exists.
  - Core tests pass when run with PYTHONPATH=sn34_discriminator/src: 20 passed.

  Big Missing Items

  1. No LoRA package exporter
     Current exporter sn34_discriminator/src/sn34disc/packaging/export_dinov3_candidate_package.py only supports layernorm + mil_topk. It
     explicitly rejects anything else.

     This blocks F.2 rental output from becoming a BitMind package.
  2. LoRA training is not fully matching the plan
     sn34_discriminator/src/sn34disc/training/train_lora.py has:
      - No real AuxFFN correction network yet.
      - No SCL loss yet.
      - Deep supervision is last 3 layers, not last 4.
      - MAC is MAC-lite: CLS + register mean + patch mean, not CLS + 4 individual REG tokens + patch mean.
      - Eval is fixed at 384, not post-training sweep over 384/448/512.
      - No T+bias+alpha calibration inside the LoRA training/eval flow.
  3. Distortion pipeline is incomplete
     sn34_discriminator/src/sn34disc/training/augmentations.py has JPEG, resize, blur, color jitter, Gaussian noise, affine nudge. It does not yet
     have:
      - speckle noise
      - organic moire
      - tone curve
      - explicit color shift
      - Gaussian severity sampler mu=3, sigma=1
      - stronger LPT-style distortion composition controls
  4. Sampler is missing GAS-week caps
     sn34_discriminator/src/sn34disc/data/hard_bucket_sampler.py does family/dataset caps, but not gasstation_iso_week caps. Also train_image.sh
     currently defaults to --sampler none, so the rental launcher does not use the hard/family sampler by default.
  5. Rental launcher defaults are wrong
     sn34_discriminator/scripts/train_image.sh defaults to the old size-safe B.2 manifest, not the B.2.9 champion manifest. It also has:
      - --sampler none
      - --deep-sup off
      - --swa-epochs 0
  6. No H+ / fusion / MetaCLIP code yet
     That is fine for now, but it means Block F.3 is still plan-only:
      - no DINOv3-H+ training launcher
      - no evidence-space fusion module
      - no MetaCLIP2/PE branch
      - no C-RADIO research branch

  What We Should Do Next
  Before rental, fix this order:

  1. Add LoRA merge/export/package path.
  2. Add LoRA train-package parity test.
  3. Fix train_image.sh defaults to B.2.9, hard sampler, deep supervision, SWA/EMA.
  4. Add AuxFFN + SCL + last-4 deep supervision.
  5. Upgrade distortions to the full LPT/NTIRE set.
  6. Add post-training inference sweep + calibration for 384/448/512.

  After those, the code will match the Block F plan closely enough to rent without wasting GPU time.


  Block F code status                                                                                                                             
                                                                                                                                                  
  Infrastructure: complete. setup.sh, smoke.sh, train_image.sh — all done.                                                                        
                                                                                                                                                  
  F.2 training code (train_lora.py): ~70% complete. Missing from the plan:                                                                        
                                                                                                                                                  
  ┌────────────────────────────────────────────────────────────┬───────────────────────────────────────────────────────────────────────────────┐  
  │                          Missing                           │                                Why it matters                                 │
  ├────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────┤  
  │ SCL (supervised contrastive loss, weight=0.05)             │ Plan explicitly requires it; pulls same-class features together               │  
  ├────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────┤  
  │ AuxFFN (inverted bottleneck for distorted features)        │ Core LPT component — corrects distorted branch features before head sees them │  
  ├────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────┤  
  │ Post-training resolution sweep (384/448/512 + calibration) │ Without this you can't pick the best inference resolution after training      │  
  ├────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────┤  
  │ LoRA merge → package export                                │ Hard requirement: submitted model.py cannot import peft                       │
  ├────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────┤  
  │ GAS-week cap in sampler                                    │ Plan requires GAS ≤ 20-26% of fake rows — current hard_bucket has no week cap │  
  └────────────────────────────────────────────────────────────┴───────────────────────────────────────────────────────────────────────────────┘  
                                                                                                                                                  
  ---                                                                                                                                             
  Is it 2026-best? Web says: mostly yes, but 3 real upgrades exist                                                                                
                                                                                                                                                  
  Validated (keep):                                                                                                                               
  - DINOv3-L backbone — still dominant across all 2026 NTIRE results                                                                              
  - LoRA for large-dataset fine-tuning — correct for F.2 scale                                                                                    
  - Pairwise LPT loss direction — sound, no red flags                                                                                             
  - EMA as stabilizer — still standard                                                                                                            
                                                                                                                                                  
  Real upgrades you're missing:                                                                                                                   
                                                                                                                                                  
  1. BEMA instead of standard EMA (OpenReview 2026)                                                                                               
  Bias-Corrected EMA eliminates the warm-up bias in standard EMA. Drop-in replacement, measurable improvement in convergence and final score. Our 
  current EMA implementation is the old way.                                                                                                      
                                                                                                                                                  
  2. RSLoRA vs DoRA — the gap at r=32 is small, but DVoRA (DoRA+VeRA) adds +0.02% parameters and shows notable accuracy gains in 2026 papers.     
  current EMA implementation is the old way.

  2. RSLoRA vs DoRA — the gap at r=32 is small, but DVoRA (DoRA+VeRA) adds +0.02% parameters and shows notable accuracy gains in 2026 papers. Worth a
  quick A/B after F.2 baseline is done, not a blocker now.

  3. Calibrated discretized voting for future fusion (arXiv 2604.25889)
  NTIRE 4th place used structured 1:2:2 voting weights across complementary streams — not naive 50/50 averaging. Relevant for when you build the Expert
  current EMA implementation is the old way.

  2. RSLoRA vs DoRA — the gap at r=32 is small, but DVoRA (DoRA+VeRA) adds +0.02% parameters and shows notable accuracy gains in 2026 papers.
  Worth a quick A/B after F.2 baseline is done, not a blocker now.

  3. Calibrated discretized voting for future fusion (arXiv 2604.25889)
  NTIRE 4th place used structured 1:2:2 voting weights across complementary streams — not naive 50/50 averaging. Relevant for when you build the
  Expert A + Expert B fusion in F.3, not F.2.

  Interesting but skip for now:
  - KID (Knowledge Injection): adds forgery localization branch + layer-wise contrast losses. Real lift but complex, adds inference overhead.
  Post-F.2.
  - SigLIP-2 as alternative backbone: promising but unproven here.

  One surprising finding: The NTIRE 2026 Robust Deepfake Detection winner used frozen DINOv3-B + linear probe + TTA. No LoRA. This doesn't mean
  LoRA is wrong — that challenge had a small dataset and optimized AUC not Brier — but it confirms the backbone quality matters more than the
  adapter method.

  ---
  Bottom line

  The code is not fully complete for F.2. The 5 missing pieces above (SCL, AuxFFN, resolution sweep, LoRA export, GAS-week cap) are all called out
   in your own plan_remaining.md. The most critical one to add before training is the LoRA merge/export — without it, you can't package after F.2
  finishes. The rest can be added to train_lora.py.

  Want me to add the missing pieces (SCL + AuxFFN + LoRA merge export + BEMA), or is one more urgent than the others?
