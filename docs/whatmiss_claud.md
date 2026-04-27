                                                                                    
  ---                                                                                                                                             
  Verdict                                                                                                                                         
                                                                                                                                                  
  The plan docs are genuinely 2026-pro — they correctly map to NTIRE 2026, HEDGE, GenD, MetaCLIP2, FSDP2-class workloads, lakeFS-grade MLOps. The 
  execution so far is not. Steps 1–6 produced a clean scaffold and a working toy package, but several modules the agent reported as "implemented" 
  are stubs that will silently produce broken training data the moment you scale beyond 58 GAS-Station rows. There is also a structural           
  mislabeling: the so-called "DINO smoke" package contains zero DINOv3 — it's a 6-feature MLP. So the single biggest risk the plan wanted V0 to   
  retire (offline DINOv3 loading from transformers) has not been retired.
                               
  You are not ready for DINOv3 training, and you are not 2026-pro yet. You are at ~35% of a real production miner.
                             
  ---                                                                                                                                             
  What is actually built (verified by direct file read)
                                                                                                                                                  
  ┌────────────────────────────────┬─────┬──────────────────────────────────────────────────────────────────┬─────────────────────────────────┐
  │             Module             │ LOC │                              State                               │              Notes              │
  ├────────────────────────────────┼─────┼──────────────────────────────────────────────────────────────────┼─────────────────────────────────┤   
  │ data/common.py                 │ 65  │ real                                                             │ hashing, parquet IO, schema     │
  ├────────────────────────────────┼─────┼──────────────────────────────────────────────────────────────────┼─────────────────────────────────┤   
  ├───────────────────────────────────┼─────┼──────────────────────────────────────────────────────────────────────┼──────────────────────────┤
  │ data/read_gasbench_configs.py     │ 60  │ real                                                                 │ parses upstream configs  │   
  ├───────────────────────────────────┼─────┼──────────────────────────────────────────────────────────────────────┼──────────────────────────┤
  │ data/build_manifest.py            │ 120 │ partial                                                              │ GAS-Station only;        │   
  │                                   │     │                                                                       │ hardcoded .local_data   │
  ├───────────────────────────────────┼─────┼───────────────────────────────────────────────────────────────────────┼─────────────────────────┤   
  │ data/dedupe_images.py             │ 54  │ partial                                                               │ sha256 + pHash within   │
  │ data/dedupe_images.py             │ 54  │ partial                                                                 │ sha256 + pHash within │   
  │                                   │     │                                                                         │  one manifest only    │   
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤   
  │ data/sample_balanced.py           │ 59  │ stub mislabeled as balanced — only per-dataset cap + shuffle            │                       │   
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤
  │ data/provenance_extractor.py      │ 46  │ stub — writes the literal string "unavailable" into a column; no        │                       │   
  │                                   │     │ extraction                                                              │                       │
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤   
  │ data/download_hf.py               │ 50  │ inspection only                                                         │                       │
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤   
  │ data/audit_priority_sources.py    │ 40  │ real                                                                    │                       │
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤
  │ packaging/common.py               │ 92  │ real, but importlib + sys.modules["sn34_package_model"] caches across   │                       │   
  │                                   │     │ calls                                                                   │                       │
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤   
  │ packaging/validate_imports.py     │ 212 │ real, the strongest module in the repo                                  │                       │
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤   
  │ packaging/test_offline_package.py │ 125 │ partial — CPU+GPU but fp32-only, no bf16, no autocast, no NaN-vs-Inf    │                       │
  │                                   │     │ separation, no golden-logits regression                                 │                       │   
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤
  │ packaging/check_logit_parity.py   │ 60  │ partial — dtype="fp32" hardcoded; no bf16; no LoRA-merge case;          │                       │   
  │                                   │     │ tolerance 1e-4 even when plan says 5e-3 for bf16                        │                       │   
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤
  │ packaging/export_safetensors.py   │ 32  │ real (Explore agent was wrong here — it does save) but only handles a   │                       │   
  │                                   │     │ flat torch checkpoint, no LoRA merge, no calibrator embedding           │                       │
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤   
  │ packaging/render_model_config.py  │ 48  │ real, minimal                                                           │                       │
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤   
  │ packaging/render_model_py.py      │ 63  │ real, minimal                                                           │                       │
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤   
  │ packaging/zip_package.py          │ 65  │ real                                                                    │                       │   
  ├───────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────────────┼───────────────────────┤
  │ packaging/package_manifest.py     │ 84  │ real                                                                    │                       │   
  │ packaging/zip_package.py                    │ 65  │ real                                                            │                     │
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤   
  │ packaging/package_manifest.py               │ 84  │ real                                                            │                     │
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤   
  │ evaluation/metrics.py                       │ 186 │ real, comprehensive (MCC, Brier, SN34 α=1.2 β=1.8, ECE,         │                     │
  │                                             │     │ per-slice)                                                      │                     │   
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤
  │ evaluation/reports.py                       │ —   │ real                                                            │                     │   
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤
  │ calibration/logit_calibrator.py             │ 121 │ real but LBFGS-on-tiny-data and never actually validated on     │                     │   
  │                                             │     │ real two-class data                                             │                     │
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤   
  │ training/losses.py                          │ 13  │ toy — only CE+Brier; no focal, no label smoothing, no           │                     │
  │                                             │     │ retention, no distillation                                      │                     │   
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤
  │ models/                                     │ 0   │ empty — no dinov3_binary.py, no token_ranker.py                 │                     │   
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤   
  │ monitoring/                                 │ 0   │ empty — no drift, cost, gpu-health, weekly-report               │                     │
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤   
  │ verification/                               │ 0   │ empty — current_contract.py promised in plan §1140-1156 doesn't │                     │   
  │                                             │     │  exist                                                          │                     │
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤   
  │ benchmark/                                  │ 0   │ empty — no runner/parser despite plan §580-597                  │                     │
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤   
  │ training/                                   │ 13  │ only losses; no train_image.py, validate.py,                    │                     │
  │                                             │     │ hard_negative_mining.py, leave_one_generator_out.py             │                     │   
  ├─────────────────────────────────────────────┼─────┼─────────────────────────────────────────────────────────────────┼─────────────────────┤
  │ packages/image_detector_dino_smoke/model.py │ 43  │ misnamed — pure MLP on global mean+std, 0 DINOv3                │                     │   
  └─────────────────────────────────────────────┴─────┴─────────────────────────────────────────────────────────────────┴─────────────────────┘
                                                                                                                                                  
  Total: ~1,800 LOC of which ~600 LOC is the active happy path. The rest is empty __init__.pys and runbooks.                                      
                             
  ---                                                                                                                                             
  Pro eval (the part you asked for)      
                                         
  A. The "DINO smoke" is not a DINO smoke
                                         
  packages/image_detector_dino_smoke/model.py is a 43-line CNN-free MLP that computes per-channel mean+std from a uint8 tensor and feeds 6        
  features to Linear(6,32)→SiLU→Linear(32,2). No transformers import. No AutoModel. No DINOv3 weights. The plan's how_todos.md §3 explicitly
  required "the DINO smoke package proves Safetensors loading and offline DINOv3 construction". This means the highest-risk failure mode of any   
  future package — from_pretrained phoning home for config or sharded weights inside model.py at sandbox load time — has not been exercised. When
  you later swap to a real facebook/dinov3-vitl16-pretrain-lvd1689m, you will discover the offline test was never testing the thing that breaks.  
                             
  Fix before anything else: build a second smoke package packages/image_detector_dino_real_smoke/ that actually loads DINOv3-B with bundled       
  config.json, run the offline test under a wiped HF_HOME, prove it never fetches.                                                                
                                                                                                                                                  
  B. Stubs disguised as features                                                                                                                  
                                         
  - sample_balanced.py: line 19 caps each dataset at 15% of max_rows, shuffles, returns. There is no class balance, no real/synthetic ratio
  enforcement, no generator-family balance, no GAS-week mixing. The summary writes by_label and by_gasstation_week, which makes the output look 
  balanced in the JSON report even when it isn't. This is a silent data-poisoning hazard for the first DINOv3 training run.                       
  - provenance_extractor.py: line 20 writes the literal string "unavailable" (or "c2pa-python") into a column called provenance_extractor. Nothing
   is extracted. The data card doesn't say so. The plan's §768-780 spec is unimplemented.                                                         
  - dedupe_images.py: groups by sha256 and pHash within one frame. Plan §222-224 ("deduplicate train versus validation") is unimplemented. Today  
  you cannot detect a real image leaking from train into val_static.
  - training/losses.py: 13 lines. No focal loss (NTIRE 2026 winner uses focal + SWA), no label smoothing, no retention loss, no distillation loss,
   despite the plan listing all of these.
                                                                                                                                                  
  C. Validation gaps in the package gates
                                                                                                                                                  
  - test_offline_package.py runs fp32 only. Plan §400 + §1012-1015 require both fp32 and bf16 paths, and bf16 is the only DINOv3 reduced-precision
   path that is safe (DINOv3 fp16 has known NaN). When you switch to bf16 training+packaging, the gate that's supposed to catch NaN won't have    
  run.                                   
  - check_logit_parity.py ties tolerance to a single 1e-4 default. Plan demands 5e-3 for bf16 and a separate parity test for                      
  merged-LoRA-against-PEFT-training-model. Today you cannot push a LoRA-merged model with confidence.
  - _load_model caches sys.modules["sn34_package_model"], so a second invocation does not test fresh imports. This will hide phone-home behavior  
  that triggers only on first import.    
  - The offline test sets HF_HUB_OFFLINE=1 after the model module has already been loaded once via cache, and never asserts that a network call   
  would actually fail (no socket.socket monkey-patch).
  - No golden-logits regression: the test runs uint8 inputs, checks shape and finiteness, but never compares against a frozen reference vector.   
  Any subtle weight regression goes undetected.
                                                                                                                                                  
  D. Calibration was never actually run  
                                                                                                                                                  
  The smoke calibration report says status: skipped_insufficient_class_coverage because the only data is 58 all-synthetic GAS-Station images. The
  LBFGS path on lines 59-71 is dead code in the only environment that has ever run it. You don't know whether your calibrator converges, whether  
  bias ever helps over temperature-only, or whether SN34 actually improves post-cal.
                                                                                                                                                  
  E. 2026 MLOps anti-patterns and absences
                                                                                                                                                  
  - No experiment tracking wired. pyproject.toml lists mlflow but no module imports it. experiment_registry.jsonl is hand-written. In 2026
  production this is a regression — MLflow auto-logging or W&B is table stakes, lakeFS+DVC for dataset versioning was the industry consolidation  
  event of late 2025.                    
  - No determinism. Zero torch.manual_seed, zero np.random.seed, zero cudnn.deterministic, no PYTHONHASHSEED. sample_balanced hardcodes           
  random_state=34 only.                  
  - No CI. Bash scripts only. No .github/workflows, no pytest config, no ruff config visible. scripts/test_step6_metrics.py exists but isn't a    
  pytest target.                         
  - JSONL registries with no file lock. Concurrent writes can corrupt. Fine for now, will fail under any parallel training.                       
  - Hardcoded paths in data/build_manifest.py, data/sample_balanced.py. Plan envisions DATA_ROOT env var; code ignores it.
  - No FSDP2 / DDP scaffold. NTIRE 2026 winner used 8×A100 with 78 GB VRAM at inference for a dual-DINOv3-7B ensemble. Even DINOv3-L FT@288 is    
  24-48 GB territory. There is no accelerate config, no torchtitan, no FSDP2 wrapper. You will hit this wall in week 2.
  - No data versioning. Manifests are immutable parquet (good), but no DVC/lakeFS, no Git-LFS pointers, no commit-hash binding between            
  code-version and dataset-version. Reproducing a checkpoint exactly is currently impossible after a week.
  - No current_contract.py despite Plan §1140-1156 marking it P0 to verify upstream contract hasn't drifted. Today you would not know if          
  BitMind/GASBench changed scoring or imports between weekly runs.
  - Two import-policy lists (validate_imports.py constants + packaging/common.py env logic) — schema drift waiting to happen. Should consolidate  
  to artifacts/reports/day0_allowed_imports.json with a single loader.                                                                            
                                                                                                                                                  
  F. What 2026 SOTA says you should add (research → architecture)                                                                                 
                                                                                                                                                  
  1. Dual-expert DINOv3 + Focal Loss + SWA is now the ground truth from NTIRE 2026 (2604.11487). Your plan acknowledges this but training code
  does not exist yet. Add focal loss + SWA before you launch the first real run, not as a v3 idea.                                                
  2. GenD (LayerNorm-only fine-tune) (2508.06248) is the cheapest, strongest 2026 cross-dataset baseline — 0.03% trainable params on CLIP/DINOv3,
  hyperspherical features, beats heavier methods on 14 cross-dataset benchmarks. Add as an Expert C heterogeneity branch. It costs almost nothing 
  to train and is exactly the de-correlated-error model your plan wants.
  3. DINOv3-H+ LoRA rank 8 α=16 + Domain-Weighted Focal Loss is the MIDOG 2025 winning recipe (2508.21041). Your plan defaults to rank 16/32; add 
  rank 8 as efficient screening run first.
  4. FSDP2 (torchtitan FSDP docs) — 7% lower peak memory and higher MFU than FSDP1, simpler param management. Make it the default scaffold for any
   ViT-L FT or ViT-H+ training. Reference torchtitan or NeMo Automodel as the starting framework instead of writing your own loop.
  5. Diffusion-feature detectors ("Who Made This?" 2510.27602, Oct 2025) — diffusion model features for AIGC detection. Worth a research-only     
  branch in V3+ for true heterogeneity vs DINOv3.                                                                                                 
  6. lakeFS / DVC: lakeFS acquired DVC in Nov 2025. Industry-standard 2026 stack is lakeFS for branching/snapshotting datasets, DVC for
  git-integrated data lineage. Your immutable parquet manifests are good but disconnected from any data-version tooling.                          
  7. Hybrid EWC + replay for weekly refresh is the modern continual-learning consensus. Plan agrees but no module exists. EWC-Guided Diffusion    
  Replay (2509.23906) is the cutting-edge hybrid for adversarial drift — relevant when GAS-Station refresh begins.
  8. Focal Temperature Scaling (2024-2026) tunes both T and γ in calibration. Your LogitCalibrator only has T+bias. Worth comparing.              
                                         
  ---                                                                                                                                             
  Critical Punch List (P0 — must land before any DINOv3 training)
                                                                                                                                                  
  1. Build a real DINOv3 smoke package (packages/image_detector_dino_real_smoke/) that constructs DINOv3-B from bundled config.json + safetensors,
   run offline test under wiped HF cache, assert no network. The current "dino_smoke" is a misnomer — it tests nothing DINO.                      
  2. Rewrite sample_balanced.py to enforce: class ratio (real/synthetic/semisynthetic), generator-family balance where metadata exists, GAS-week
  mix target ~30%, dataset dominance cap. Today's version silently fails balance.                                                                 
  3. Add cross-split leakage detection to dedupe_images.py: a detect_split_leakage(train_df, val_df) that joins on sha256 AND pHash and fails
  build if any overlap.                                                                                                                           
  4. Add bf16 path to test_offline_package.py with torch.autocast(dtype=torch.bfloat16), separate NaN/Inf assertions, and a golden-logits         
  regression artifact (frozen tensor checked into artifacts/reports/).
  5. Add bf16 + tolerance switching to check_logit_parity.py (5e-3 for bf16) and add a LoRA-merge parity case that loads both unmerged PEFT model 
  and merged exported model.             
  6. Network-block assertion in offline test: monkey-patch socket.socket to raise during the test so phone-home actually fails loud.              
  7. Drop sys.modules cache in packaging/common.py load_model_module, or invalidate it between calls — fresh import each time.
  8. Implement verification/current_contract.py — verify upstream bitmind-subnet and gasbench haven't changed Safetensors spec, scoring,          
  allowed-imports since Day-0 snapshot. Hard-fail before training.
  9. Implement models/dinov3_binary.py — frozen probe + LoRA + full-FT modes, MAC head (CLS + register + mean patch + token-ranked), bf16-first.  
  10. Implement training/train_image.py with deterministic seed + cuDNN deterministic + checkpoint-best-by-SN34 + per-step MLflow logging.
  11. Wire MLflow end-to-end. Auto-log hyperparameters, loss curves, artifacts. Replace hand-written experiment_registry.jsonl.                   
  12. Validate LogitCalibrator on real 50/50 data before any push gate trusts it. Currently dead-code.
  13. Add focal loss + label smoothing to training/losses.py. NTIRE 2026 winner is focal-loss-driven.                                             
  14. Replace bare except in dedupe_images.py:17 with except (UnidentifiedImageError, OSError, FileNotFoundError).                                
  15. Add a metrics regression test: load the GASBench records.parquet, recompute MCC/Brier/SN34 locally, assert exact match. Today's "matches    
  GASBench exactly" claim has no artifact.                                                                                                        
                                                                                                                                                  
  High Punch List (P1 — must land before second mainnet push)                                                                                     
                                                                                                                                                  
  16. models/token_ranker.py — patch-token L2-rank pooling (plan §817-831).                                                                       
  17. training/validate.py — multi-split eval runner (val_static, val_gas_recent, val_gas_old, val_semisynthetic, val_distorted, val_faces,       
  val_low_quality, val_high_res).                                                                                                                 
  18. training/leave_one_generator_out.py — hold out one synthetic generator, score, repeat.                                                      
  19. training/transformation_gap.py — Level 0–4 distortion robustness measurement.                                                               
  20. training/hard_negative_mining.py — read failure parquet, build targeted manifest, oversample.                                               
  21. monitoring/drift_monitor.py — daily during refresh, weekly otherwise; flag SN34 drop >0.03.
  22. monitoring/cost_tracker.py — GPU-hours, $/candidate, $/pushed model.                                                                        
  23. monitoring/weekly_report.py — markdown summary, champion vs candidate.
  24. monitoring/gpu_health.py — temp/util/VRAM polling.                                                                                          
  25. monitoring/competitor_monitor.py + threshold_tracker.py — push-timing against WTA decay.
  26. FSDP2 scaffold for ViT-L+ training (torchtitan or NeMo Automodel reference).                                                                
  27. DVC or lakeFS integration for manifest versioning.                                                                                          
  28. CI pipeline: pytest + ruff + import-validator on every PR, blocking.                                                                        
  29. scripts/preflight_image.sh made fail-closed: must run import-val + offline test + parity + GASBench debug or refuse to zip.                 
  30. Slot-aware push gating: submission_registry.jsonl rows must include slot_id/slot_role/previous_zip_path_for_rollback before push, with      
  auto-confirmation prompt on champion-slot overwrite.                                                                                            
                                                                                                                                                  
  Architecture-grade gaps (the structural 2026 stuff)                                                                                             
                                                                                                                                                  
  - No data lineage: dataset HF revision recorded but no commit-binding to manifest; rebuild a year later is impossible.                          
  - No model lineage: registries record rows but no parent→child chain across V1→V1.5→V1.6 or weekly-refresh fine-tunes.                          
  - No automated re-verification of Day-0: snapshots are static. Should rerun weekly and diff.                                                    
  - No fail-alert system: package test failures land in JSON, no webhook.                                                                         
  - No DDP/FSDP2 path: blocks ViT-H+ entirely.                                                                                                    
  - No diffusion-feature branch experimentation slot: 2026 SOTA is moving here, plan does not prepare a research stub.                            
  - No GenD-style LayerNorm-only branch: cheapest 2026 generalization win, plan misses it.
                                                                                                                                                  
  ---                                    
  Bottom line for the other agent                                                                                                                 
                                                                                                                                                  
  Tell them: stop the empty __init__.py cargo-culting and stop calling stubs "implemented". Specifically — the things that are actually done are: 
  scaffold, V0 toy package, package validators, GASBench debug pipeline, metric formulas, registry skeletons. Everything else in models/,         
  monitoring/, verification/, benchmark/, and most of training/ is not started. The DINO smoke is not a DINO smoke. The "balanced" sampler is not 
  balanced. Provenance extraction is not extracting. Calibration has never been validated on real two-class data. Logit-parity and offline tests  
  both lack bf16 paths despite bf16 being the mandated DINOv3 precision. Do not start DINOv3 training until items 1–15 above ship. After that,    
  GenD-LN-only branch + FSDP2 + lakeFS are the three cheapest 2026 upgrades that will materially differentiate this miner.                        
                                                                                                                                                  
  Sources
                                                                                                                                                  
  - NTIRE 2026 Robust AI-Generated Image Detection Challenge winner (dual-DINOv3-7B + Focal + SWA)
  - Deepfake Detection that Generalizes Across Benchmarks — GenD (LN-only fine-tune)                                                              
  - Efficient Fine-Tuning of DINOv3 (MIDOG 2025 Task 2 winner) — DINOv3-H+ LoRA r=8 α=16 + Domain-Weighted Focal Loss
  - Who Made This? Diffusion-feature deepfake detection (Oct 2025)
  - PyTorch FSDP2 — torchtitan FSDP docs 
  - FeatDistill — multi-expert ensemble for AIGC detection
  - EWC-Guided Diffusion Replay for continual learning
  - Data Versioning ML Best Practices 2026 — lakeFS + DVC consolidation      