_family', 'generator_model', 'generator_hotkey', 'generator_uid', 'gasstation_week', 'width', 'height', 'sha2     
     … +9 lines (ctrl+o to expand)                         
                                                        
● Bash(python3 -c "                                                   
      import pandas as pd…)                                             
● Bash(python3 -c "
      import pandas as pd…)
  ⎿  Running…

────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 Bash command

   python3 -c "
   import pandas as pd
   df = pd.read_parquet('sn34_discriminator/artifacts/manifests/block_b2_cached_images_manifest_strict_deduped_size_safe.parquet')
   print('=== dataset top 25 ===')
   print(df['dataset'].value_counts().head(25).to_string())
   print()
   print('=== gasstation_week ===')
   print(df['gasstation_week'].value_counts(dropna=False).head(10).to_string())
   print()
   print('=== vertical ===')
      import pandas as pd…)
● ⎿  Running…

✢ Des=== dataset9topn25e===spec… (1m 35s · ↓ 6.3k tokens)                                                                                         
  ⎿  datasetn B.2.9 manifest spec (schema, slices, targets)
     gasstation-generated-images        9084r            
     … +52 lines (ctrl+o to expand)                        ocked by #9
                9   t           u     i  -        i     › blocked by #10
● Bash(python3 -c "                                                                                                               
      import pandas as pd…)                                             
  ⎿  === smaller / token-coverage generator families ===             
─────generator_family                                                 ────────────────────────────────────────────────────────────────────────────
     pica-100k                                           185                                                                                      
     … +27 lines (ctrl+o to expand)                                                                                                               
   sc                           i     s                                                                    ~75k uncached · /clear to start fresh
● Inspected the current B.2 manifest. Now I have the evidence to be pro about this. Here's what I found and the concrete B.2.9 spec.              
                                                                                                                                                  
  What the current manifest actually shows                                                                                                        
                                                                                                                                                  
  block_b2_cached_images_manifest_strict_deduped_size_safe.parquet — 31,254 rows. The failing GASBench domains are present, just artificially     
  capped at ~100 rows:                                                                                                                            
                                                                                                                                                  
  ┌─────────────────────┬──────────────┬───────────────┐                                                                                          
  │       Domain        │ Current rows │ GASBench acc  │                                                                                          
  ├─────────────────────┼──────────────┼───────────────┤                                                                                          
  │ genimage-midjourney │          100 │           64% │                                                                                          
  ├─────────────────────┼──────────────┼───────────────┤                                                                                          
  │ fakeclue-fake-doc   │          100 │           36% │                                                                                          
  ├─────────────────────┼──────────────┼───────────────┤                                                                                          
  │ fakeclue-fake-ffpp  │           88 │           35% │                                                                                          
  ├─────────────────────┼──────────────┼───────────────┤                                                                                          
  │ nano-banana-150k    │          100 │           64% │                                                                                          
  ├─────────────────────┼──────────────┼───────────────┤                                                                                          
  │ pica-100k           │          185 │           78% │                                                                                          
  ├─────────────────────┼──────────────┼───────────────┤                                                                                          
  │ celeb-a-hq          │            0 │ 69% (real FP) │                                                                                          
  ├─────────────────────┼──────────────┼───────────────┤                                                                                          
  │ GAS W18+            │            0 │         68.8% │                                                                                          
  └─────────────────────┴──────────────┴───────────────┘                                                                                          
                                                                                                                                                  
  So this is not "we never pulled them" — it's "we capped each tiny source at 100 and never pulled celeb-a-hq or fresh GAS at all." Easy fix.     
                                                                                                                                                  
  Real-side is also skewed: ~50% of real images are faces (FaceDisguise + Mandrillus + SoloFace + FDDB). No FFHQ, no broad COCO, no celeb-a-hq.
  That explains the celeb-a-hq real → "fake" false positives.      
                                                                                                                                                  
  B.2.9 manifest spec — concrete numbers                           
                                                                                                                                                  
  Schema additions (new columns, additive only)                   
                                                                                                                                                  
  domain                 # faces | documents | scenes | art | satellite | food | animals | driving | medical | receipts | general
  generator_family_type  # gan | diffusion_unet | diffusion_dit | flow_matching | var | autoregressive | hybrid | face_swap_classical | unknown   
  deepfake_type          # fully_synthetic | face_swap | face_reenactment | face_attribute | doc_synthesis | inpaint | outpaint | i2i | na
  Existing dataset_revision already serves as source_revision. No column rename — additive.                                                       
                                                                                                                                                  
  P0 pulls (evidence-backed by E.2 failure — must do)                
                                                                                                                                                  
  ┌──────────────────────────────┬──────────────────┬───────────────────┐
  │            Source            │ Current → Target │     Rationale     │
  ├──────────────────────────────┼──────────────────┼───────────────────┤                                                                         
  │ gasstation W18 + W19 (delta) │ 0 → 6,000        │ E.2 W18 = 68.8%   │
  ├──────────────────────────────┼──────────────────┼───────────────────┤                                                                         
  │ bitmind/FakeClue fake-doc    │ 100 → 1,500      │ E.2 = 36%         │                                                                         
  ├──────────────────────────────┼──────────────────┼───────────────────┤                                                                         
  │ bitmind/FakeClue fake-ffpp   │ 88 → 1,500       │ E.2 = 35%         │                                                                         
  ├──────────────────────────────┼──────────────────┼───────────────────┤
  │ bitmind/Nano-banana-150k     │ 100 → 1,500      │ E.2 = 64%         │                                                                         
  ├──────────────────────────────┼──────────────────┼───────────────────┤
  │ bitmind/GenImage_MidJourney  │ 100 → 1,500      │ E.2 = 64%         │
  ├──────────────────────────────┼──────────────────┼───────────────────┤
  │ bitmind/celeb-a-hq (as REAL) │ 0 → 1,500        │ E.2 = 69% real FP │                                                                         
  └──────────────────────────────┴──────────────────┴───────────────────┘                                                                         
                                                                                                                                                  
  P1 pulls (generator diversity, lower priority)                                                                                                  
                                                                   
  ┌────────────────────────┬──────────────────┐                                                                                                   
  │         Source         │ Current → Target │                    
  ├────────────────────────┼──────────────────┤                                                                                                   
  │ bitmind/JourneyDB      │ 100 → 800        │                   
  ├────────────────────────┼──────────────────┤                                                                                                   
  │ bitmind/PICA-100K      │ 185 → 800        │
  ├────────────────────────┼──────────────────┤                                                                                                   
  │ bitmind/ideogram-27k   │ 100 → 600        │         
  ├────────────────────────┼──────────────────┤                                                                                                   
  │ bitmind/klingai-images │ 90 → 600         │                    
  ├────────────────────────┼──────────────────┤                      
  │ bitmind/SFHQ parts 1–4 │ 100×4 → 500×4    │                   
  ├────────────────────────┼──────────────────┤
  │ bitmind/face-swap      │ 998 → 1,500      │         
  └────────────────────────┴──────────────────┘                                                                                                   
                                                                   
  P2 pulls (real-side widening)                                                                                                                   
                                                                   
  ┌───────────────────────────────────┬──────────────────┐           
  │              Source               │ Current → Target │        
  ├───────────────────────────────────┼──────────────────┤                                                                                        
  │ bitmind/ffhq-256 (real)           │ 0 → 1,500        │
  ├───────────────────────────────────┼──────────────────┤                                                                                        
  │ bitmind/open-image-v7-256 (real)  │ 100 → 1,500      │
  ├───────────────────────────────────┼──────────────────┤                                                                                        
  │ bitmind/MS-COCO-unique-256 (real) │ 0 → 1,000        │
  └───────────────────────────────────┴──────────────────┘         
                                                                     
  Targets after pull                                              
                                                                   
  - Total real: ~22,500 (from 14,498)                                
  - Total synthetic + semisynthetic: ~30,000 (from 16,756)                                                                                        
  - GAS weeks present: ≥ 4 (W15, W17, W18, W19)                      
                                                                                                                                                  
  I'm not chasing the original 30K/30K target rigidly — the priority is fixing the failing slices, not hitting an arbitrary count.                
                                                                   
  Validation slices to rebuild                                                                                                                    
                                                                   
  Keep existing 5 (val_static, val_distorted, val_faces, val_low_quality, val_documents).                                                         
                                                                   
  Add 6 new:                                                                                                                                      
  - val_nano_banana (≥500 fake)                                    
  - val_genimage_mj (≥500 fake)                                                                                                                   
  - val_gas_w18 (≥500 fake fresh)                                 
  - val_fakeclue_doc (≥300 fake — doc-style)                                                                                                      
  - val_fakeclue_ffpp (≥300 fake — face-swap)                      
  - val_celeb_a_hq (≥500 real — FP guard)                                                                                                         
                                                                  
  Calibration split                                                                                                                               
                                                                     
  - 1,500 rows held out from training, drawn proportionally across all P0 domains.                                                                
  - Used only by F.1 logit-shift α and T+bias refit.               
  - Disjoint from GASBench E.2 records — no leakage.                                                                                              
                                                                                                                                                  
  Slice gates before repair training starts                                                                                                       
                                                                                                                                                  
  - Every P0 domain: ≥500 train + ≥200 val rows after size-safe filter.                                                                           
  - Calibration split: ≥150 rows per P0 domain.                      
  - Manifest passes existing size-safe pipeline (size_filter_status==ok).                                                                         
                                                                  
  Watch-outs I will not gloss over                                                                                                                
                                                                                                                                                  
  1. Verify HF dataset names before pulling. The other agent's list was plausible but several names need confirmation (bitmind/celeb-a-hq vs      
  bitmind/celeba-hq, etc.). I'll dry-run hf list before any download (Task #10).                                                                  
  2. The ScaleDF arXiv 2510.16320 reference and "top miners at Brier 0.021" claim were not verified by me in this session. I'm acting on the local
   E.2 evidence, not on those external claims.                     
  3. A 30K/30K target is nice but not the gate. The gate is "every failing slice has ≥500 rows and Brier improves on the new validation."         
  4. Repair training first, not architecture changes. DINOv3-L + LayerNorm-only + mil_topk + 288/squish + γ=2.0 + hard-bucket + DCPT L2 stays     
  locked. We are diagnosing data, not chasing recipes.                                                                                            
  5. F.1 α calibration is parallel infra, not the main fix. Worth ~+0.02 SN34. Useful but not load-bearing.                                       
                                                                                                                                                  
  What I want to do next                                             
                                                                                                                                                  
  Approve this spec and I will:                                                                                                                   
  1. Mark Task #9 complete, start Task #10 (verify HF names, dry-run).
  2. Once names are verified, run delta pulls for P0 (start with gasstation W18/W19 since it's the fastest and uses our existing                  
  gas_delta_pull.py).                                                                                                                             
  3. Update plan_remaining.md §13 step 7b with these concrete numbers so the doc matches reality.                                                 
  4. Implement F.1 α as parallel infra in a separate task track.                                                                                  
                                                                                                                                                  
  Two confirmations I need from you before I pull:                                                                                                
  - OK to write this spec into docs/b29_manifest_spec.md as the source of truth?                                                                  
  - Disk + HF bandwidth budget — P0 alone is ~12K new images, P1 ~6K, P2 ~4K. ~22K image downloads total. If your local box has the headroom we
  can do it overnight; if not, we stage P0 first.                                                                                                 
                                                                     
  Tell me go P0, go all, or push back on any number above.  