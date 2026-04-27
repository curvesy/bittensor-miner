                                                                                    
● Here is the pro evaluation. I read every src/ module directly, ran a 2026 staff-level audit, and pulled six fresh 2026 references. Verdict
  first, then verified facts, then the punch list.                                                                                                
                                                                                                                                                  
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
                                         
✻ Cooked for 7m 5s                                                                                                                                
                                                                                                                                                  
※ recap: Goal is to evaluate the SN34 discriminator project's plan and steps 1–6 code against 2026 SOTA; just delivered the pro audit showing     
  scaffold is real but the "DINO smoke" is a misnamed MLP and key modules (sample_balanced, provenance, dedupe, models/, training/) are stubs or  
  empty. Next action is for you to hand the punch list to the other agent and start with item 1: build a real DINOv3 smoke package. (disable      
  recaps in /config)                                                                                                                              
                                                                                                                                                  
❯ ok i get i put all you said under @docs/whatmiss_claud.md index project what is remain fram the @docs/how_todos.md @docs/how_todos.md           
  @docs/architecture_final.md  and plan and steps @docs/plan_final.md you know also 1. Build broader pure synthetic data: at least 5000           
  synthetic, 5 generator families, more GAS weeks.                                                                                                
    2. Rebuild balanced train/val/calibration splits.                                                                                             
    3. Rerun dedupe/leakage.                                                                                                                      
    4. Train DINOv3-B/L again on candidate data.                                                                                                  
    5. Calibrate again.                                                                                                                           
    6. Solve DINO package/export path with offline weights.                                                                                       
    7. Run package preflight, GASBench debug/small/GAS-Station-only.                                                                              
    8. Push only if slot/rollback rules are confirmed.                                                                                            
   also i want later complite data even better and best before rent also mlflow or wand db is better i dont get what should we realy fo and what  
  is remain from plan and all 3 4 docs or etc ?? and what you see                                                                                 
  ⎿  Read docs/whatmiss_claud.md (253 lines)
  ⎿  Read docs/how_todos.md (681 lines)
  ⎿  Read docs/architecture_final.md (1182 lines)                               
  ⎿  Read docs/plan_final.md (1096 lines)
                                                                                                                                                  
● Good call saving the eval. Now here's the consolidated picture across all four docs + my eval + your 8 points + the data/MLflow questions. I
  read plan_final.md (1095 L), architecture_final.md (1182 L), how_todos.md (681 L) and todos_final.md (970 L) end-to-end against what's actually 
  in src/sn34disc/.
                                                                                                                                                  
  ---
  1. What "done" really means right now                                                                                                           
                                                                                                                                                  
  what_till_now.md says Steps 1–6 are done. After verifying:
                                                                                                                                                  
  ┌────────────────────────┬──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │        Doc step        │                                                      Truth                                                       │   
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Step 1 Day-0           │ ✅ done. All day0_* reports + current_contract.json exist. Open hole: DINOv3 license-acceptance is recorded as   │
  │ (how_todos.md §38,     │ TODO not as DONE; Day-0 must be re-run weekly per plan_final.md §613.                                            │
  │ todos_final.md §12)    │                                                                                                                  │   
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Step 2 Scaffold (§82 / │ ✅ tree exists. Hole: half the directories are empty __init__.py.                                                │   
  │  §49)                  │                                                                                                                  │
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤   
  │ Step 3 V0 / DINO smoke │ ⚠️  partial. The package loads + GASBench debug passes. But packages/image_detector_dino_smoke/model.py is a      │
  │  (§143 / §68)          │ 6-feature MLP, not DINOv3. The thing the plan wanted V0 to retire (offline from_pretrained of DINOv3) is         │   
  │                        │ untested.                                                                                                        │
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤   
  │ Step 4 Package tools   │ ⚠️  7/8 real, 1 narrow. fp32-only offline test, fp32-only parity test, no LoRA-merge case, no bf16, no            │
  │ (§204 / §86)           │ socket-block, no golden-logits regression. export_safetensors.py only handles flat checkpoints, no LoRA merge /  │   
  │                        │ no calibrator embedding.                                                                                         │
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Step 5 Data (§266 /    │ ⚠️  partial. Tier-0 manifest exists (58 rows). sample_balanced.py does not balance by class, generator family, or │   
  │ §118)                  │  GAS-week. provenance_extractor.py writes a literal string, no extraction. dedupe_images.py lacks cross-split    │
  │                        │ leakage. No Tier-1 real / Tier-1 synthetic / semisynthetic / calibration / leave-one-generator-out splits exist. │   
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Step 6 Metrics +       │ ✅ metrics formulas correct. ⚠️  calibration code exists but was skipped on the only data ever run                │
  │ calibration (§312 /    │ (all-synthetic). LBFGS path is dead code in your environment. No regression test against GASBench                │   
  │ §145)                  │ records.parquet.                                                                                                 │
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤   
  │ Step 7 DINOv3 baseline │ ❌ NOT STARTED. models/dinov3_binary.py doesn't exist. inspect_backbone_config.py doesn't exist.                 │
  │  (§366 / §164)         │                                                                                                                  │   
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Step 8 LoRA / Full FT  │ ❌ NOT STARTED. models/dinov3_lora.py doesn't exist.                                                             │   
  │ (§423 / §186)          │                                                                                                                  │   
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Step 9 Calibration     │ ❌ NOT STARTED as a gate (the calibrator class exists but no no-go gates).                                       │   
  │ gates (§475 / §209)    │                                                                                                                  │   
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Step 10 Benchmark +    │ ❌ NOT STARTED. benchmark/run_gasbench.py, benchmark/parse_results.py empty. No push runbook executed.           │   
  │ push (§525 / §233)     │                                                                                                                  │   
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Step 11 Weekly refresh │ ❌ NOT STARTED. No monitoring/drift_monitor.py, monitoring/weekly_report.py. No replay buffer.                   │   
  │  (§573 / §258)         │                                                                                                                  │   
  ├────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ Step 12 Expand (§619 / │ ❌ NOT STARTED. No token-ranker, no two-expert, no MetaCLIP2, no GLASS.                                          │   
  │  §276)                 │                                                                                                                  │   
  └────────────────────────┴──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                                                                                                                  
  So you are roughly 35% complete. Steps 1–6 are foundationally there but Steps 3, 5, 6 each have a serious crack that will explode the moment you
   scale.
                                                                                                                                                  
  ---             
  2. The remaining-work index, by doc
                                                                                                                                                  
  From how_todos.md
                                                                                                                                                  
  - Steps 7–12 entire (six steps).                                                                                                                
  - Direct-DINO build order points 8–12 (manifests, metrics, training, calibrator, benchmark, LoRA).
                                                                                                                                                  
  From architecture_final.md
                                                                                                                                                  
  Modules whose spec exists and code does not:                                                                                                    
  - models/: dinov3_binary.py, inspect_backbone_config.py, token_ranker.py
  - training/: train_image.py, validate.py, hard_negative_mining.py, leave_one_generator_out.py, transformation_gap.py                            
  - benchmark/: run_gasbench.py, parse_results.py, compare_runs.py                                                    
  - monitoring/: drift_monitor.py, competitor_monitor.py, threshold_tracker.py, gpu_health.py, cost_tracker.py, weekly_report.py                  
  - verification/: current_contract.py (P0)                                                                                                       
  - data/: video_sampler.py, audio_preprocess.py                                                                                                  
  - calibration/: calibrator.py no-go gates                                                                                                       
  - Architecture sections that are policy without implementation: Synthetic Coverage Gate (§212), Two-Expert Architecture (§304), GLASS /         
  Locate-Then-Examine (§321), MetaCLIP2 Branch (§333), Knowledge Retention (§1004), Orthogonal Feature Track (§1018), Distillation (§1028), Fusion
   Optimization (§1038), Self-Generation (§1049), Controlled TTA (§1059)                                                                          
                                                                                                                                                  
  From plan_final.md                                                                                                                              
                                                                                                                                                  
  - Phase 5–7 acceptance gates (V1, V1.5, mainnet candidate)                                                                                      
  - All validation splits §227–240 (val_static, val_gas_recent, val_gas_old, val_semisynthetic, val_distorted, val_faces, val_documents,          
  val_nature, val_low_quality, val_high_res, val_human)                                                                                           
  - Initial data mix §207–224 enforcement
  - Continual Learning Upgrade Policy §1085 (replay buffer)                                                                                       
  - Synthetic Coverage Gate (counts ≥5000 real, ≥5000 synthetic, ≥1000 semisynth, ≥5 generator families, ≥2 GAS-weeks)                            
  - Wallet/Hotkey verification §352–364                                                                                                           
  - WTA Timing Policy §884                                                                                                                        
  - Slot-aware push gating §116–133                                                                                                               
                                                                                                                                                  
  From todos_final.md                                                                                                                             
                                                                                                                                                  
  Backlog High Priority unimplemented: token ranker, semisynthetic gates, leave-one-generator-out, transformation robustness, drift monitor,      
  benchmark parser, package manifest extras (logit_parity_status 6 fields), submission_registry slot fields. Backlog Medium / Research items
  intentionally deferred.                                                                                                                         
                  
  From whatmiss_claud.md (my eval)

  P0 fixes 1–15: real DINO smoke, balanced sampler, leakage detection, bf16 in offline test, bf16+LoRA-merge in parity, socket-block, kill        
  sys.modules cache, current_contract.py, dinov3_binary.py, train_image.py, MLflow wiring, calibration on real data, focal loss + label smoothing,
   fix bare except, metrics regression vs GASBench. P1 16–30: monitoring stack, FSDP2, lakeFS/DVC, CI, fail-closed preflight.                     
                  
  ---
  3. What you should actually do next — single ordered plan
                                                                                                                                                  
  Your 8-point follow-up is mostly right but it's in the wrong order for safety. Here's the merged sequence. Each block has a gate — don't move
  forward until it passes.                                                                                                                        
                  
  Block A — Plumbing fixes (3–5 days, no GPU rental)                                                                                              
                  
  A1. verification/current_contract.py — re-verify upstream weekly. Fail if Safetensors spec or imports drift.                                    
  A2. Fix packaging/common.py — drop sys.modules cache, fresh import per call. Add socket.socket monkey-patch in test_offline_package.py.
  A3. Add bf16 path + NaN/Inf separation + golden-logits regression to test_offline_package.py.                                                   
  A4. Add bf16 + tolerance switching + LoRA-merge case to check_logit_parity.py. Expand the 6 parity fields into the package manifest.            
  A5. Rewrite data/sample_balanced.py — class ratio, generator-family balance, GAS-week mix target ~30%, dataset dominance cap, fail loud if not  
  met.                                                                                                                                            
  A6. Add detect_split_leakage(train_df, val_df) to data/dedupe_images.py — joins on sha256 AND pHash, fails build on overlap.                    
  A7. Add focal loss + label smoothing to training/losses.py (NTIRE 2026 winner uses focal).                                                      
  A8. Replace bare except in dedupe_images.py:17 with explicit exception classes.                                                                 
  A9. Build a real DINO smoke package (packages/image_detector_dino_real_smoke/) that loads facebook/dinov3-vitb16 from bundled config +          
  safetensors, run offline test under wiped HF_HOME, assert no network. This is the single most important blocker — it tests the offline-DINOv3   
  path before you commit.                                                                                                                         
  Gate A: real DINO smoke passes preflight; balanced sampler proven on a 4-class toy manifest; logit parity green on a real merged-LoRA toy.      
                                                                                                                                                  
  Block B — Data completion (1–2 weeks, mostly disk + bandwidth)                                                                                  
                                                                                                                                                  
  You asked about getting the best data before renting. This is right. The minimum Synthetic Coverage Gate the plan now defines                   
  (architecture_final.md §212):
  - ≥5,000 real images (Tier 1 sources, deduped)                                                                                                  
  - ≥5,000 pure synthetic across ≥5 generator families (Dalle-3, JourneyDB, Midjourney/GenImage, Klingai, Ideogram, SyntheticFacesHQ — pick 5)    
  - ≥1,000 semisynthetic / hard-case (bitmind/face-swap, bitmind/FakeClue, Rapidata/bananamark-dataset)                                       
  - ≥2 GAS-Station weeks (so old-week vs new-week split is meaningful)                                                                            
                                                                                                                                                  
  For "even better and best before renting":                                                                                                      
  - Push real to ~25–50k from nlphuji/flickr30k + bitmind/bm-eidon-image + a slice of drawthingsai/megalith-10m.                                  
  - Push synthetic to ~25–50k across 6–8 families.                                                                                                
  - Push semisynth to ~5–10k.                     
  - Pull 4 GAS-Station weeks (not just 2) and tag each for replay buffer use.                                                                     
                                                                             
  B1. data/download_hf.py — implement snapshot mode with huggingface_hub.snapshot_download, write revision + access date.                         
  B2. Build metadata/dataset_audit.csv rows per dataset with license, gated, training_allowed, redistribution_allowed, risk_level.                
  B3. Generate Tier-1 real / Tier-1 synthetic / Tier-1 semisynth manifests.                                                                       
  B4. Run dedupe (within each manifest) AND cross-split leakage check.                                                                            
  B5. Build the validation splits the plan demands: val_static, val_gas_recent, val_gas_old, val_semisynthetic, val_distorted, val_faces, plus a  
  separate calibration split disjoint from both train and val.                                                                                    
  B6. Write data cards for each new dataset.                                                                                                      
  Gate B: Synthetic Coverage Gate passes; cross-split leakage report is empty; calibration split has both classes ≥500 samples.                   
                                                                                                                                                  
  Block C — First real model (frozen DINOv3-B/L, single GPU)                                                                                      
                                                                                                                                                  
  C1. models/inspect_backbone_config.py — extract image_mean / image_std / crop_size / num_register_tokens per checkpoint, write JSON, hard-code  
  into rendered model.py.
  C2. models/dinov3_binary.py — frozen probe with MAC head (CLS + register summary + mean-patch + token-ranked patch).                            
  C3. training/train_image.py — config-driven, deterministic seeds (torch.manual_seed, np.random.seed, cudnn.deterministic, PYTHONHASHSEED), bf16 
  autocast, AdamW with split LRs, cosine + warmup, save best-by-SN34, MLflow auto-log.                                                            
  C4. training/validate.py — multi-split eval runner reporting MCC/Brier/SN34/ECE/per-slice.                                                      
  C5. Calibrate on the held-out calibration split — temperature-only first, then T+bias. Verify SN34 doesn't regress.                             
  C6. Render and preflight DINOv3-B package. Run GASBench debug → small → gasstation-only.                                                        
  Gate C: local SN34 ≥ 0.55 on val_static and val_gas_recent; bf16 parity within 5e-3; no semisynth recall collapse.                              
                                                                                                                                                  
  Block D — Push gate (only if Block C is good)                                                                                                   
                                                                                                                                                  
  D1. monitoring/cost_tracker.py (yes, before push — you need to know per-candidate cost).                                                        
  D2. Slot-aware push: confirm submissions_max from a test upload, record slot_id / slot_role / previous_zip_path_for_rollback in submission
  registry before pushing.                                                                                                                        
  D3. Wallet + hotkey + netuid 34 verification in a runbook.
  D4. Push manually via gascli d push. Poll gascli d perf until terminal.                                                                         
  D5. Compare network SN34 to local SN34. If gap >0.05, treat as private-holdout mismatch and stop pushing.                                       
                                                                                                                                                  
  Block E — Then upgrades (rent GPU here, not before)                                                                                             
                                                                                                                                                  
  - DINOv3-L LoRA r=16 (then r=8, then r=32) → V1.5 candidate.                                                                                    
  - DINOv3-L full fine-tune at 288 if you have A100 80GB → V1.5-FT.
  - Token-ranking head + MAC head if not already → V1.6.                                                                                          
  - Distortion curriculum (Levels 0–4) → V1.7.                                                                                                    
  - Two-expert (broad + high-res) → V2.                                                                                                           
  - Weekly refresh + replay buffer + drift monitor → continual-learning loop.                                                                     
  - GenD LayerNorm-only branch as cheap heterogeneous Expert C.                                                                                   
  - MetaCLIP2 huge as later heterogeneous branch.                                                                                                 
                                                                                                                                                  
  ---                                                                                                                                             
  4. MLflow vs W&B — 2026 honest take                                                                                                             
                                                                                                                                                  
  For your specific situation (solo miner, rented cloud GPUs, no team, mainnet weekly refresh):
                                                                                                                                                  
  - W&B: faster to set up (one-line auto-logging), best UI for vision work, free Personal tier covers single-user workloads. Cloud-hosted means   
  you depend on their backend; your run history lives on their servers.                                                                           
  - MLflow: open-source, self-hosted by default (mlflow server on the same machine writes to local SQLite + filesystem). You own your data; works 
  offline and on rented spot instances; Databricks ecosystem is irrelevant to you. UI is uglier than W&B but the API is fine.                     
   
  My recommendation: W&B for speed, MLflow if you want every run artifact under your filesystem. The plan currently says MLflow (pyproject.toml   
  lists mlflow>=3.0.0) but nothing imports it. Either is fine — pick one and wire it inside training/train_image.py from day one so you never have
   to retrofit. The 2026 industry split is roughly W&B 60% / MLflow 30% / "neither + custom JSONL" 10%. You're currently in the third bucket,     
  which is the worst.

  A 2026 stack that combines them: W&B (or MLflow) for experiment tracking + lakeFS or DVC for dataset versioning + your own JSONL registries for 
  submission/package state. That's the right mix.
                                                                                                                                                  
  ---             
  5. The honest order summary
                                                                                                                                                  
  Your 8 points reordered + my missing P0s inserted:
                                                                                                                                                  
  1. Block A first (plumbing — current_contract, real DINO smoke, balanced sampler, leakage check, bf16 paths, focal loss, fixed offline test). No
   GPU spend.                                                                                                                                     
  2. Block B (broader data — your point 1, but with cross-split leakage and calibration split — your points 2-3 expanded).                        
  3. Block C (DINOv3 frozen probe + train + calibrate — your points 4–5–6 — wired with MLflow/W&B from day 1).                                    
  4. Block D (preflight + push if gates pass — your points 7-8 with slot/rollback registry fields).                                               
  5. Block E (LoRA, full FT, ensembles, weekly loop — only after blocks A–D are stable).                                                          
                                                                                                                                                  
  Don't rent GPUs until end of Block B. A laptop 3070 is enough for Block A and most of Block B. Frozen DINOv3-B at 224 also runs on an 8 GB GPU  
  for proof-of-life.                                                                                                                              
                                                                                                                                                  
  Don't push to mainnet until Block C gate is green AND current_contract.py says upstream hasn't changed since Day-0.                             
   
  The plan is good. The architecture doc is good. The TODO doc is exhaustive. The execution is behind. Block A is the cheapest, fastest leverage  
  you have — it costs you 3-5 days and removes most of the silent-failure modes that would burn a week of GPU rental later.
                                                                                                                                                  
✻ Brewed for 2m 19s              
