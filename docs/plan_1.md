ation/failure_buckets.py

• Ran pwd
  └ /home/sina/projects/BitMind_discriminator

• Ran ps -eo pid,etime,pcpu,pmem,cmd | rg 'gasbench|sn34disc|train_frozen_probe|python3'
  └       1       00:00  0.0  0.0 bwrap --new-session --die-with-parent --ro-bind / / --dev /dev --bind /tmp /tmp --bind /home/sina/projects/
    BitMind_discriminator /home/sina/projects/BitMind_discriminator --ro-bind /home/sina/projects/BitMind_discriminator/.git /home/sina/projects/
    … +94 lines (ctrl + t to view transcript)
          2       00:00 60.0  0.0 /usr/bin/zsh -c ps -eo pid,etime,pcpu,pmem,cmd | rg 'gasbench|sn34disc|train_frozen_probe|python3'
          4       00:00  0.0  0.0 rg gasbench|sn34disc|train_frozen_probe|python3

• Explored
  └ List reports
    List manifests

──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• There are no active gasbench/training Python jobs now, so the shutdown did not leave a running process. The latest artifacts are from 2026-04-27
  around 17:07-18:17, which means the later Block B rebuild and both DINO candidate evaluations finished before power-off.

• Ran python3 -m json.tool sn34_discriminator/artifacts/reports/block_b_cached_images_manifest.json
  └ {
        "by_gasstation_week": {
    … +62 lines (ctrl + t to view transcript)
        "status": "pass"
    }

• Ran python3 -m json.tool sn34_discriminator/artifacts/reports/block_b_cached_images_dedupe.json
  └ {
        "drop_exact_duplicates": true,
    … +7 lines (ctrl + t to view transcript)
        "status": "pass"
    }

• Ran python3 -m json.tool sn34_discriminator/artifacts/reports/block_b_strict_coverage_gate.json
  └ {
        "allowed_use": "candidate_training",
    … +67 lines (ctrl + t to view transcript)
        "status": "pass"
    }

• Ran python3 -m json.tool sn34_discriminator/artifacts/reports/block_b_candidate_image_splits.json
  └ {
        "by_dataset": {
    … +113 lines (ctrl + t to view transcript)
        "status": "pass"
    }

• Ran python3 -m json.tool sn34_discriminator/runs/experiments/frozen_probe_dinov3_b_block_b_candidate/train_report.json
  └ {
        "backbone_hidden_size": 768,
    … +76 lines (ctrl + t to view transcript)
        "weight_decay": 0.0001
    }

• Ran python3 -m json.tool sn34_discriminator/artifacts/reports/frozen_probe_dinov3_b_block_b_candidate_calibration.json
  └ {
        "after": {
    … +41 lines (ctrl + t to view transcript)
        "use_bias": true
    }

• Ran python3 -m json.tool sn34_discriminator/runs/experiments/frozen_probe_dinov3_l_block_b_candidate/train_report.json
  └ {
        "backbone_hidden_size": 1024,
    … +76 lines (ctrl + t to view transcript)
        "weight_decay": 0.0001
    }

• Ran python3 -m json.tool sn34_discriminator/artifacts/reports/frozen_probe_dinov3_l_block_b_candidate_calibration.json
  └ {
        "after": {
    … +41 lines (ctrl + t to view transcript)
        "use_bias": true
    }

──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• The important part: the initial split failure you pasted was fixed afterward. The final split report is status: pass with zero pHash leakage
  across train/val/calibration, so the latest state is clean.

• Explored
  └ Read data_registry.jsonl, model_registry.jsonl, experiment_registry.jsonl
    List experiments

──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• I checked the workspace. No active gasbench, sn34disc, or training process is running now, so the PC shutdown did not leave a live job half-
  running.

  What happened:

  1. The logs you pasted show an earlier Block B data phase.
      - GASBench downloaded extra real/synthetic datasets.
      - GAS-Station refresh found 2026W15 plus existing 2026W17.
      - First candidate split failed because pHash near-duplicates crossed train/val/calibration.
      - That failure was correct and expected.
  2. After that, the stricter fix did happen.
      - block_b_cached_images_manifest_strict_deduped.parquet was created.
      - Final strict coverage gate passed.
      - Final candidate split passed with 0 SHA256 leakage and 0 pHash leakage.
  3. Final Block B data state:
      - raw manifest: 30,727 rows
      - strict deduped manifest: 28,883 rows
      - real: 14,504
      - synthetic: 13,281
      - semisynthetic: 1,098
      - generator families: 43
      - GAS weeks: 2
      - candidate split: 10,000 rows, balanced train/val/calibration
  4. Models also completed after that:
      - DINOv3-B Block B run finished: val SN34 0.776598
      - DINOv3-L Block B run finished: val SN34 0.817339
      - DINOv3-L is currently the better local baseline.
      - Calibration reports and failure-bucket reports exist for both.
  5. Git status shows expected local work, not corruption:
      - modified docs/registries/reports
      - new strict manifests
      - new DINO B/L reports
      - new failure_buckets.py

  So the current state is good. The scary “candidate splits fail” log was an old intermediate failure, and the later final split is clean. Nothing
  indicates the shutdown broke the project.


› ok explain all you do to the code to in last changes and why is that test on local and code not complite and data code not complite for rent
  gpu ?? and tell me what is remain we should do please all other steps or block remain and we should do explain all in detail dont miss single
  thing


• I’ll verify the exact changed files and summarize them by purpose: data, evaluation, model runs, docs, and registries. I’ll only inspect; no
  edits or new runs.

• Ran git diff --stat
  └  docs/pleasereadthis.md                             | 234 ++++++++++++++++++---
     docs/what_till_now.md                              | 189 +++++++++++++++++
    … +7 lines (ctrl + t to view transcript)
     .../artifacts/reports/block_b_coverage_gate.json   |  50 ++---
     10 files changed, 454 insertions(+), 77 deletions(-)

• Ran git diff -- docs/pleasereadthis.md docs/what_till_now.md | rg '^\+|^-|^@@'
  └ --- a/docs/pleasereadthis.md
    +++ b/docs/pleasereadthis.md
    … +431 lines (ctrl + t to view transcript)
    +4. Add token-ranked/MAC pooling and compare against the simple frozen probe.
    +5. Package only the best candidate after it beats this baseline and survives calibration.

• Ran git diff -- sn34_discriminator/artifacts/registries/data_registry.jsonl sn34_discriminator/artifacts/registries/model_registry.jsonl
  │ sn34_discriminator/artifacts/registries/experiment_registry.jsonl
  └ diff --git a/sn34_discriminator/artifacts/registries/data_registry.jsonl b/sn34_discriminator/artifacts/registries/data_registry.jsonl
    index 412cdf2..f35b7d7 100644
    … +42 lines (ctrl + t to view transcript)
    [0.229, 0.224, 0.225], "model_type": "frozen_dinov3_binary_probe", "run_stage": "block_b_candidate", "status":
    "trained_calibrated_not_packaged_not_push_ready", "ts_unix": 1777249633}

• Explored
  └ Read failure_buckets.py

──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• What Changed In Code
  The only new source code in the last change is sn34_discriminator/src/sn34disc/evaluation/failure_buckets.py. It reads a failure parquet from
  evaluation and creates a JSON report grouped by failure type, dataset, media type, generator model, and GAS week. I added it because raw “103
  failures” is not actionable; we need to know whether the model is failing on GAS-Station, face-swap, real faces, documents, etc.

  It outputs examples of overconfident false positives and false negatives. That matters because high-confidence wrong predictions are the next
  training target. For SN34, fixing those improves both MCC and Brier/calibration.

  What Changed In Data Artifacts
  The Block B cached image manifest was rebuilt after the extra downloads. Final raw cache is 30,727 images. Then exact dedupe created 29,927
  rows, and strict exact+pHash dedupe created 28,883 rows. The strict version is the one we trust for training.

  Final strict Block B data:

  - 14,504 real
  - 13,281 pure synthetic
  - 1,098 semisynthetic/hard
  - 43 generator families
  - 2 GAS-Station weeks: 2026W15, 2026W17

  Then the candidate split was rebuilt correctly:

  - 10,000 total rows
  - train: 3,500 real + 3,500 positive
  - val: 750 real + 750 positive
  - calibration: 750 real + 750 positive
  - cross-split SHA256 leakage: 0
  - cross-split pHash leakage: 0

  The earlier split failure you saw was real, but it was fixed by strict pHash dedupe before final splitting.

  What Changed In Model Runs
  Two real local frozen-probe DINO runs completed on the Block B data.

  DINOv3-B:

  - backbone: facebook/dinov3-vitb16-pretrain-lvd1689m
  - 1 epoch, batch 16
  - val SN34: 0.776598
  - val Brier: 0.052061
  - val MCC: 0.862674
  - calibration improved SN34 from 0.773981 to 0.777748

  DINOv3-L:

  - backbone: facebook/dinov3-vitl16-pretrain-lvd1689m
  - 1 epoch, batch 4
  - val SN34: 0.817339
  - val Brier: 0.042028
  - val MCC: 0.883374
  - calibration split after calibration: 0.811417

  DINOv3-L is currently the best local baseline. It reduced false positives versus B, but it still misses GAS-Station and face-swap/hard synthetic
  cases.

  What Changed In Docs And Registries
  I updated docs/pleasereadthis.md and docs/what_till_now.md so they no longer say Block B is blocked. They now record the strict data gate,
  DINOv3-B result, DINOv3-L result, failure buckets, and next steps.

  I also updated:

  - data_registry.jsonl with Block B strict data and split entries
  - model_registry.jsonl with DINOv3-B and DINOv3-L model artifacts
  - experiment_registry.jsonl with model metrics and failure-bucket summaries

  Is This Complete For Rent GPU?
  Not yet. It is complete enough to prove the local pipeline is real and choose the next direction. It is not complete enough for serious rented
  GPU full training.

  What is ready:

  - data download/cache path
  - manifest building
  - strict dedupe
  - leakage-safe splits
  - frozen DINOv3-B/L training
  - evaluation
  - calibration
  - failure analysis
  - local artifact tracking

  What is not ready:

  - no hard-bucket sampler yet
  - no image-size safety filter yet
  - no token-ranked/MAC head yet
  - no DINOv3-L multi-epoch serious run yet
  - no full fine-tune yet
  - no packaged DINOv3-L candidate yet
  - no GASBench small/full/gasstation-only candidate benchmark yet
  - no testnet week
  - no mainnet push readiness

  Remaining Blocks
  Next immediate block is still research/training, not push.

  1. Add huge-image safety filter because PIL warned about a 102M-pixel image.
  2. Build hard-bucket sampling from failures: GAS-Station misses, face-swap misses, hard real false positives.
  3. Train DINOv3-L second candidate with hard-bucket weighting and/or more epochs.
  4. Add token-ranked/MAC pooling and compare against the current DINOv3-L baseline.
  5. Recalibrate every candidate on the balanced calibration split.
  6. Package only the best candidate.
  7. Run package import validation, offline fp32/bf16 tests, no network, no NaN/Inf, logit parity.
  8. Run GASBench debug, then small, then gasstation-only.
  9. Only after stable local results, do a testnet/prod-style week.
  10. Mainnet only after rollback package, slot behavior, and benchmark gates are proven.

  Current best baseline to beat: DINOv3-L frozen probe, val SN34 0.817339.


› ok did you rember the black a b c d or etc explain all remain please all dont miss anything


• Yes. The plan is organized as blocks. Current state: Block A mostly done, Block B done for first candidate baseline, Block C started, Blocks D+
  not done.

  Block A: Plumbing / Contract / Package Safety
  Status: mostly done.

  Completed:

  - Verified SN34/GASBench contract.
  - Built project scaffold.
  - Built smoke package.
  - Built import validator, offline package test, zip/manifest tooling.
  - Added fp32/bf16 offline checks.
  - Added no-NaN/no-Inf checks.
  - Added logit parity fields.
  - Built proof DINO offline package path.

  Remaining:

  - LoRA merge parity only when we actually train LoRA.
  - Keep weekly contract re-check before push.

  Block B: Data Build / Candidate Splits
  Status: done for first real candidate baseline.

  Completed:

  - Downloaded/indexed broader real/synthetic/semisynthetic cache.
  - Strict SHA256 + pHash dedupe.
  - Built 10k balanced train/val/calibration split.
  - Passed leakage checks.
  - Passed coverage gate.

  Remaining:

  - Add more GAS-Station weeks when available.
  - Later build bigger full-data split for serious GPU training.
  - Add huge-image safety filter before more training.

  Block C: Research / Local Model Training
  Status: started.

  Completed:

  - DINOv3-B frozen probe baseline.
  - DINOv3-L frozen probe baseline.
  - Calibration.
  - Failure-bucket reports.
  - Current best: DINOv3-L, SN34 0.817339.

  Remaining:

  - Hard-bucket sampler: GAS-Station misses, face-swap misses, hard real false positives.
  - DINOv3-L second run with hard-bucket weighting/more epochs.
  - Token-ranked/MAC head.
  - Distortion curriculum.
  - TTA test only if runtime margin is safe.
  - Compare by SN34, Brier, MCC, ECE, per-generator, semisynthetic FNR.

  Block D: Packaging Candidate
  Status: not done for real candidate.

  Remaining:

  - Export best DINO candidate into Safetensors package.
  - Ensure no runtime downloads.
  - Ensure no peft, no blocked imports.
  - Bundle needed config/processor/backbone/head/calibrator.
  - Run import validator.
  - Run offline fp32/bf16 package tests.
  - Run no-network test.
  - Run logit parity.
  - Create package manifest and zip.

  Block E: GASBench Local Benchmark
  Status: not done for real candidate.

  Remaining:

  - Run GASBench debug.
  - Run GASBench small.
  - Run GASBench gasstation-only.
  - Run full only after small/gasstation-only are clean.
  - Compare against current local baseline.
  - Reject if Brier/calibration worsens.

  Block F: Rented GPU Serious Training
  Status: not started.

  Remaining:

  - Move data/manifests/code to GPU machine.
  - Use fixed snapshot data, not streaming.
  - Train stronger DINOv3-L or DINOv3-H+ candidate.
  - Possibly full fine-tune if budget allows.
  - Track all runs with registry/MLflow.
  - Re-run calibration and failure analysis.
  - Bring best checkpoint back and package locally.

  Block G: Testnet / Prod-Style Week
  Status: not started.

  Remaining:

  - Run daily refresh loop for about one week.
  - Pull new GAS-Station data.
  - Rebuild manifests safely.
  - Benchmark champion vs candidate.
  - Track drift.
  - Test rollback procedure.
  - Verify submissions_max, slots, vertical/reward pool behavior.

  Block H: Mainnet Push
  Status: not ready.

  Remaining:

  - Confirm wallet/hotkey.
  - Confirm slot count from live response.
  - Keep rollback package.
  - Push only if local GASBench gates pass.
  - Do not reimplement gascli d push.
  - Monitor after push.

  Block I: Weekly Operations
  Status: future loop.

  Remaining:

  - Weekly or continuous GAS-Station refresh.
  - Replay buffer from previous weeks.
  - Drift monitor.
  - Hard-negative mining.
  - Candidate rotation.
  - Champion/candidate/rollback slot policy.
  - Recalibration after every meaningful data shift.

  Immediate next block is still Block C: hard-bucket sampler + stronger DINOv3-L candidate.
                                                                                
  Where you are RIGHT NOW (verified 2026-04-28)                                                                                                   
                                                                                                                                                  
  ┌─────────────────────────────────────────┬───────────────────┬────────────────────────────────────────────────────────────────────────────┐ 
  │                  Block                  │      Status       │                                   Notes                                    │    
  ├─────────────────────────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────────────────┤ 
  │ A Plumbing/contract/package safety      │ ✅ 95% done       │ Only LoRA-merge parity remains (waits for a LoRA candidate)                │    
  ├─────────────────────────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────────────────┤    
  │ B Candidate data + splits               │ ✅ Strict gate    │ 28,883 strict-deduped (14,504 real / 13,281 synth / 1,098 semi / 43        │    
  │                                         │ passes            │ generators / 2 GAS weeks). 10k leakage-free split.                         │    
  ├─────────────────────────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────────────────┤    
  │ C Local research/training               │ ⚠️  Only 2 of ~10  │ DINOv3-B: SN34 0.7766. DINOv3-L: SN34 0.8173 (best). Both 1 epoch only.    │    
  │                                         │ runs done         │                                                                            │ 
  ├─────────────────────────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────────────────┤    
  │ D Package real candidate                │ ❌ Not done       │ The DINOv3-L candidate has not been packaged/preflighted/parity-tested     │ 
  ├─────────────────────────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────────────────┤    
  │ E GASBench benchmarks                   │ ❌ Not done on    │ Only the toy smoke package was benchmarked                                 │    
  │ (debug→small→gasstation→full)           │ candidate         │                                                                            │
  ├─────────────────────────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────────────────┤    
  │ F Rent GPU + serious training           │ ❌ Not started    │ Need scaffold + bigger data + tracker first                                │
  ├─────────────────────────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────────────────┤    
  │ G Testnet (netuid 379) — 1 week         │ ❌ Not started    │                                                                            │
  ├─────────────────────────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────────────────┤    
  │ H Mainnet push (netuid 34)              │ ❌ Not ready      │                                                                            │
  ├─────────────────────────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────────────────┤    
  │ I Weekly refresh / continual loop       │ ❌ Not started    │                                                                            │
  └─────────────────────────────────────────┴───────────────────┴────────────────────────────────────────────────────────────────────────────┘    
                  
  Bottom line: you are at the exit of Block B, halfway through Block C. Renting GPU now is premature — the local pipeline still has 4 silent gaps 
  that would burn a week of GPU rental.
                                                                                                                                                  
  ---             
  What the latest agent actually changed (since last session)
                                                             
  1. Strict pHash dedupe — created block_b_cached_images_manifest_strict_deduped.parquet (28,883 rows). Old non-strict split had pHash leakage;
  the strict version has 0 SHA256/pHash overlap across train/val/cal.                                                                             
  2. Coverage gate now passes — block_b_strict_coverage_gate.json flips to pass, allowed_use: candidate_training. 14k real / 13k synth / 1k semi /
   43 families / 2 GAS weeks (2026W15 + 2026W17).                                                                                                 
  3. Two candidate baselines trained — DINOv3-B (1 epoch, batch 16) → val SN34 0.7766. DINOv3-L (1 epoch, batch 4) → val SN34 0.8173 (best).
  4. Calibration confirmed working on real 2-class data — DINOv3-L T=0.965, bias=±0.23, ECE 0.020→0.017.                                          
  5. Failure-bucket analyzer added — src/sn34disc/evaluation/failure_buckets.py. Gives per-dataset / per-generator / per-week / per-failure-type  
  breakdowns with overconfident-wrong examples.                                                                                                   
  6. Registries updated — data_registry.jsonl, model_registry.jsonl, experiment_registry.jsonl now contain the Block B manifest, both DINOv3 runs,
   and failure summaries.                                                                                                                         
  7. build_block_b_from_cache.sh modified — pulled extra --full datasets (klingai-images, imagine-grok, stable-imagenet1k-flat, fake_sdxl_12k 1-4,
   Midjourneyv5-5K).                                                                                                                              
  
  ---                                                                                                                                             
  Why the local pipeline is NOT ready for rented GPU
                                                    
  These are the silent failures that will cost you a week of GPU $$ if you skip them:
                                                                                                                                                  
  1. Train↔package preprocessing parity is untested. Training uses transformers AutoImageProcessor (PIL → resize → center-crop → float). The      
  packaged model.py uses F.interpolate(uint8/255, bilinear). These produce different logits. Calibration fitted in training will be wrong at      
  inference.                                                                                                                                      
  2. Calibrator is not embedded in the package. Best DINOv3-L head is trained + calibrated, but the calibrator (safetensors with T + bias) is
  never copied into the export. Push-time the model would run uncalibrated → Brier collapses → SN34 collapses.                                    
  3. No image-size safety filter. PIL emits "DecompressionBombWarning" on >89M-pixel images; one >100M-pixel image was seen in cache. On a rented
  A100 that's an OOM crash mid-epoch.                                                                                                             
  4. forensic_loss (focal + label smoothing + Brier) is defined but not wired. train_frozen_probe.py only uses ce_plus_brier_loss. NTIRE 2026
  winner is focal+SWA — you have neither yet.                                                                                                     
  5. No multi-epoch / hard-bucket / SWA training. Both runs are 1 epoch only. The semisynthetic FNR (25%) and GAS-Station miss (21 misses
  concentrated in 2026W15) are recoverable with hard-bucket weighting + 3-5 epochs.                                                               
  6. No FSDP2 / accelerate scaffold. Rented A100/H100 needs a launcher; you currently have a single-process train loop.
  7. No GASBench candidate benchmark. Only the smoke MLP went through gasbench run. The DINOv3-L package has never been                           
  GASBench-debug/small/gasstation-only-validated, so we don't know if its loader, dtype path, or runtime budget actually works under the validator
   harness.                                                                                                                                       
  8. Only 2 GAS-Station weeks. Plan demands ≥2 (we have it), but for the replay buffer in continual learning you want 4+ weeks. Pull more weeks   
  while you're still local.                                                                                                                       
  9. MLflow flag exists but mlflow is not installed. No actual experiment tracking is happening — you're hand-writing JSONL.
                                                                                                                                                  
  ---             
  THE COMPLETE PLAN — hand this to your agent                                                                                                     
                                                                                                                                                  
  Order is rigid. Each block has a gate: don't move forward until it passes. No mainnet anywhere in this list — Block H is the earliest mainnet
  decision point, and it sits behind 6 gates.                                                                                                     
                  
  BLOCK A.1 — Finish Block A (≈ 1 day, no GPU)                                                                                                    
                  
  ▎ Block A is 95% done. Close these last items so future LoRA work doesn't backslide.                                                            
                  
  - A.1.1 Add packaging/validate_train_package_parity.py. Inputs: 32 fixed images. Loads them through the training pipeline (AutoImageProcessor) →
   backbone+head → logits_train. Loads the same 32 through the packaged model.py (uint8 → F.interpolate → backbone+head) → logits_package. Assert
  max_abs_diff < 1e-3 AND prediction_agreement == 1.0. Wire into scripts/preflight_image.sh.                                                      
  - A.1.2 Add data/image_size_filter.py — drop any image whose width*height > 50_000_000 from the manifest before training. Re-emit the strict
  manifest with a _size_safe suffix.                                                                                                              
  - A.1.3 pip install mlflow and run a smoke mlflow server --backend-store-uri ./.mlruns --default-artifact-root ./.mlartifacts & once. Verify
  --enable-mlflow actually logs in train_frozen_probe.py. (Only do this here so renting-GPU runs already have it.)                                
  - A.1.4 Add deterministic seeding helper training/determinism.py — sets torch.manual_seed, np.random.seed, random.seed,
  cudnn.deterministic=True, cudnn.benchmark=False, PYTHONHASHSEED. Call it from every training script.                                            
  - Gate A.1: parity test passes on the proof DINOv3-B package; size filter drops all >50MP images; MLflow run shows up; determinism produces
  byte-identical logits across two runs.                                                                                                          
                  
  BLOCK B.2 — Data widening before GPU rental (≈ 2-4 days, just disk + bandwidth)                                                                 
                  
  ▎ Goal: graduate from "minimum gate" 28k to "rental-grade" 50-100k with 4 GAS weeks. Do this on local disk; rented GPU just reads from S3/R2.   
                  
  - B.2.1 Pull GAS-Station weeks 2026W14, 2026W16, 2026W18 (or whatever exists) to get ≥ 4 weeks total. Tag week → enables val_gas_recent /       
  val_gas_old / replay buffer.
  - B.2.2 Triple real images: pull nlphuji/flickr30k full, bitmind/bm-eidon-image full, and a 30k slice of drawthingsai/megalith-10m. Target ≥    
  30,000 real.                                                                                                                                    
  - B.2.3 Triple synthetic: pull bitmind/Dalle-3-1M 10k slice, bitmind/JourneyDB 10k, bitmind/GenImage_MidJourney 10k. Target ≥ 30,000 synth
  across ≥ 8 generator families.                                                                                                                  
  - B.2.4 Debug the 7 silent-failure datasets (openfake-real, openfake-fake, ideogram-27k, fakeclue-fake-doc, SFHQ-part4, megalith-10m,
  celeb-a-hq). Likely HF auth or license-gating; record per-dataset reason in metadata/dataset_audit.csv.                                         
  - B.2.5 Re-run strict pHash dedupe on the bigger cache. Re-emit block_b_v2_strict_deduped.parquet.
  - B.2.6 Build the plan-required validation slices in data/build_validation_slices.py:                                                           
    - val_static (held-out general)                                                                                                               
    - val_gas_recent (latest GAS week)                                                                                                            
    - val_gas_old (oldest GAS week)                                                                                                               
    - val_semisynthetic (face-swap + FakeClue)                                                                                                    
    - val_distorted (apply JPEG q=50, downscale 2×, gaussian blur σ=1)                                                                            
    - val_faces (FFHQ, FaceDisguiseDB)                                                                                                            
    - val_documents (OCR, receipts, satellite)                                                                                                    
    - val_low_quality (low-res or compressed)                                                                                                     
  - B.2.7 Cross-split leakage check across all new slices.                                                                                        
  - B.2.8 Set up DVC (cheaper than lakeFS for solo) — dvc init, track artifacts/manifests/*.parquet, push to local .dvc-cache/ (or R2 if          
  available). Now you can reproduce the exact dataset behind any model run.                                                                       
  - Gate B.2: ≥ 30k real, ≥ 30k synth, ≥ 5k semi, ≥ 8 generator families, ≥ 4 GAS weeks; all 8 validation slices built; cross-split leakage = 0;  
  DVC dvc status clean.                                                                                                                           
                  
  BLOCK C.2 — Stronger local candidate (≈ 2-3 days, RTX 3070 enough)                                                                              
                  
  ▎ Goal: beat current DINOv3-L SN34 0.817 with a model you actually trust to package.                                                            
                  
  - C.2.1 Wire forensic_loss into train_frozen_probe.py via --loss {ce_brier, forensic}. Use focal_gamma=2.0, focal_alpha=0.25,                   
  label_smoothing=0.05, brier_weight=0.25.
  - C.2.2 Add hard-bucket weighted sampler in data/hard_bucket_sampler.py — read failure parquet, build per-sample weights = base + 2× for samples
   in a failed bucket. Oversample face-swap, GAS-Station 2026W15, FaceDisguiseDB, Aslan-OCR.                                                      
  - C.2.3 Add MAC head in models/dinov3_binary.py: pool = concat([CLS, mean_register_tokens, mean_patch_tokens, top-k_token_ranked_patch_tokens])
  → LayerNorm → Linear(4*hidden, 2). Compare against current CLS-only head.                                                                       
  - C.2.4 Add SWA in training/swa.py — average best-3-epoch heads via torch.optim.swa_utils. NTIRE 2026 winner uses this.
  - C.2.5 Train DINOv3-L candidate v2: forensic_loss + hard-bucket sampler + MAC head + SWA, 3 epochs, batch 4, MLflow logged.                    
  - C.2.6 Run validate.py on all 8 validation slices, not just val. Report per-slice MCC/Brier/SN34/ECE.                                          
  - C.2.7 Fit calibrator on calibration split. Reject if SN34 regresses on any slice.                                                             
  - C.2.8 Add leave-one-generator-out in evaluation/leave_one_generator_out.py — for each generator family in train, retrain head excluding it,   
  score on held-out slice. Report worst family — that's your generalization weakness.                                                             
  - Gate C.2: candidate beats DINOv3-L baseline on val_static AND val_gas_recent AND no slice regresses by >0.03 SN34; calibration improves Brier 
  without regressing SN34; LOGO worst-family SN34 ≥ 0.65.                                                                                         
                  
  BLOCK D — Package the real candidate (≈ 1 day)                                                                                                  
                  
  - D.1 Extend export_dinov3_frozen_package.py to embed calibrator into the package. Either: (a) write calibrator.safetensors next to             
  head.safetensors and load it in model.py's load_model(), OR (b) fold T+bias directly into the head's final Linear layer (preferred — one less
  file, one less import).                                                                                                                         
  - D.2 Render package for the C.2 winner. Run validate_imports.py, test_offline_package.py (fp32 + bf16, network-blocked, golden logits
  regenerated), check_logit_parity.py, validate_train_package_parity.py (the new one from A.1.1).                                                 
  - D.3 zip_package.py → image_detector_dinov3_l_block_c2.zip. Check size < 5 GB (slot limit).
  - D.4 Update package_registry.jsonl with sha256, parity status, calibrator-embedded flag, slot intent.                                          
  - Gate D: every preflight step is pass; train↔package parity max_abs_diff < 1e-3; ZIP loads under wiped HF_HOME; bf16 forward returns finite    
  logits.                                                                                                                                         
                                                                                                                                                  
  BLOCK E — GASBench local benchmarks (≈ 1 day)                                                                                                   
                  
  - E.1 gasbench run --image-model <package.zip> --modality image --debug — confirms loader works under harness.                                  
  - E.2 gasbench run --small — first real validator-style score.
  - E.3 gasbench run --gasstation-only — measures GAS-Station-specific behavior (highest weight in scoring).                                      
  - E.4 gasbench run --full only if small + gasstation-only show no red flags.                                                                    
  - E.5 Parse benchmark records.parquet through evaluation/failure_buckets.py. Compare to local val numbers — if GASBench small SN34 vs local val 
  SN34 gap > 0.05 → stop, you have a private-holdout / preprocessing mismatch.                                                                    
  - Gate E: full GASBench SN34 ≥ 0.70 AND within 0.05 of local val SN34 AND runtime margin ≥ 25%.                                                 
                                                                                                                                                  
  BLOCK F — Rent the GPU (now, not earlier) (≈ 3-5 days, ~$200-500)                                                                               
                                                                                                                                                  
  - F.1 Pick instance: A100 80GB for DINOv3-L full FT or DINOv3-H+ LoRA. Lambda/Vast/RunPod, spot OK. Persistent volume for .local_data/sn34      
  (50-100 GB).    
  - F.2 Add training/distributed.py with FSDP2 (torch.distributed.fsdp with fully_shard API) — torchtitan-style, not FSDP1. Wrap DINOv3 backbone  
  in fully_shard(), head in DDP-equivalent. bf16 mixed precision.                                                                                 
  - F.3 Sync code via git, sync data via DVC pull (or rclone copy from R2).
  - F.4 Run 3 candidate experiments in parallel (or serially on one A100):                                                                        
    - F.4.a DINOv3-L full FT @ 224, bf16, 5 epochs, focal+SWA, hard-bucket — biggest expected lift                                                
    - F.4.b DINOv3-L LoRA r=8 α=16 (MIDOG 2025 recipe), domain-weighted focal — cheap candidate, must merge_and_unload() before export            
    - F.4.c GenD LayerNorm-only (LN-params-only fine-tune) on DINOv3-L — 0.03% trainable params, 2026 SOTA cross-dataset baseline; cheap          
  heterogeneous expert                                                                                                                            
  - F.5 Run all 3 against the 8 validation slices + LOGO. Pick the winner by SN34 on val_gas_recent (most predictive of mainnet score).           
  - F.6 Optional: train a second expert (DINOv3-L FT @ 288 high-res) and a models/two_expert.py averaging fusion. Skip if time-constrained.       
  - F.7 Bring winner checkpoint back. Re-run Block D + Block E locally for the rental winner.                                                     
  - Gate F: rental winner beats local C.2 winner by ≥ 0.03 SN34 on val_gas_recent; FSDP2 run is reproducible from manifest+seed; cost-tracker     
  shows total spend.                                                                                                                              
                                                                                                                                                  
  BLOCK G — Testnet (netuid 379), 1 full week                                                                                                     
                  
  - G.1 Verify wallet/hotkey/coldkey for testnet. Confirm slot count from a test upload (gascli d push --testnet).                                
  - G.2 Push rental winner to testnet slot 1. Push DINOv3-L Block C.2 candidate to slot 2 as rollback. Leave slot 3 for next week's candidate.
  - G.3 Build monitoring/:                                                                                                                        
    - drift_monitor.py — daily, alert if SN34 drops > 0.03 vs week start                                                                          
    - cost_tracker.py — GPU-hours, $ per candidate, $ per pushed model                                                                            
    - gpu_health.py — temp, util, VRAM (just nvidia-smi --query-gpu=...)                                                                          
    - weekly_report.py — markdown summary with champion vs candidate                                                                              
  - G.4 Practice rollback via gascli d once. Confirm slot 2 takes over within expected window.                                                    
  - G.5 Pull next GAS-Station week mid-cycle, retrain calibrator on fresh calibration split, push as a small refresh — this rehearses the         
  continual loop before mainnet.                                                                                                                  
  - G.6 Build training/replay_buffer.py — sample 30% from prior weeks, 70% from current. Hybrid EWC + replay (2509.23906 recipe) optional.        
  - Gate G: 7 days of stable testnet operation; one rollback rehearsal completed; one refresh cycle completed; drift monitor produced weekly      
  report; private-holdout vs local gap stable < 0.05.                                                                                             
                                                                                                                                                  
  BLOCK H — Mainnet decision (netuid 34)                                                                                                          
                  
  - H.1 Re-run verification/current_contract.py against the current bitmind-subnet and gasbench HEAD. Hard-fail if Safetensors spec, scoring, or  
  import allowlist drifted since Day-0.
  - H.2 Re-confirm wallet/hotkey/netuid 34. Confirm submissions_max from a live testnet response.                                                 
  - H.3 Push rental winner to mainnet slot 1. Push C.2 baseline to slot 2 as rollback. Leave slot 3 empty for next week.                          
  - H.4 Poll gascli d perf until terminal. Compare network SN34 to local val SN34. If gap > 0.05 → trigger rollback immediately.                  
  - H.5 Start weekly cycle (Block I).                                                                                                             
                                                                                                                                                  
  BLOCK I — Weekly continual loop (forever after)                                                                                                 
                                                                                                                                                  
  - Monday: pull new GAS week, drift monitor.                                                                                                     
  - Tuesday: replay-buffer refresh training, recalibrate.
  - Wednesday: full validation slice eval.                                                                                                        
  - Thursday: package + preflight + GASBench small.                                                                                               
  - Friday: push if SN34 beats champion by ≥ 0.01; otherwise hold.                                                                                
  - Saturday/Sunday: weekly report, cost report, hard-negative mining for next week.                                                              
                                                                                                                                                  
  ---                                                                                                                                             
  Concrete handoff checklist for your agent                                                                                                       
                                                                                                                                                  
  Give the agent this exact ordered list:
                                                                                                                                                  
  1. Implement A.1.1 train↔package parity validator and wire into preflight.
  2. Implement A.1.2 image-size filter and rebuild manifest.                                                                                      
  3. Install mlflow, verify --enable-mlflow logs (A.1.3).
  4. Add training/determinism.py and call it everywhere (A.1.4).                                                                                  
  5. Pull 2 more GAS-Station weeks (B.2.1).                                                                                                       
  6. Triple real + synth dataset slices, debug 7 silent-fail datasets (B.2.2-B.2.4).                                                              
  7. Re-dedupe, build all 8 validation slices, leakage check (B.2.5-B.2.7).                                                                       
  8. dvc init + track manifests (B.2.8).                                                                                                          
  9. Wire forensic_loss into train_frozen_probe.py (C.2.1).                                                                                       
  10. Add hard-bucket sampler from failure parquet (C.2.2).                                                                                       
  11. Add MAC head to dinov3_binary.py (C.2.3).                                                                                                   
  12. Add SWA (C.2.4).                                                                                                                            
  13. Train DINOv3-L candidate v2: 3 epochs, forensic+hard-bucket+MAC+SWA, MLflow (C.2.5).                                                        
  14. Run validate.py on all 8 slices + LOGO + calibrate (C.2.6-C.2.8).                                                                           
  15. Embed calibrator into package (D.1).                                                                                                        
  16. Render + preflight + parity + zip the C.2 winner (D.2-D.4).                                                                                 
  17. Run GASBench debug→small→gasstation-only→full on the package (E.1-E.5).                                                                     
  18. STOP. Report results to user. DO NOT rent GPU until user approves Block F.                                                                  
                                                                                                                                                  
  After Block E gate passes, the user (you) decides whether to spend on Block F (rented GPU). Don't let the agent rent on its own.                
                                                                                                                                                  
  ---                                                                                                                                             
  MLflow vs W&B — final 2026 verdict for you
                                                                                                                                                  
  Use MLflow here. Reason: you're a solo miner on rented spot instances; MLflow is offline-first, writes to your filesystem, and meshes with your
  existing JSONL registries. W&B is prettier but adds a cloud dependency you don't need. Add DVC for data versioning — lakeFS+DVC consolidated    
  late 2025; DVC alone is enough for one person.
                                                                                                                                                  
  ---             
  Key truths to keep in mind:
  - Current best local SN34 is 0.817 on 1500 val samples — that's a baseline, not a champion.                                                     
  - Renting GPU before Block A.1+B.2+C.2+D+E is wasted money.                                
  - Mainnet readiness needs all 8 gates (A.1, B.2, C.2, D, E, F, G, H), not just a high SN34.                                                     
  - The single highest-leverage thing left is train↔package preprocessing parity (A.1.1) — without it, every score you've measured locally is     
  potentially wrong at inference time.      