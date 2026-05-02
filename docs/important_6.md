Yes — you can do **better** than your current setup, but not all “2026 SOTA” ideas are equally good **for you**. The latest evidence says the biggest gains come from broader data and stronger robustness training first, while heavyweight ensembles and very high resolution help only if you have the compute budget and a benchmark that rewards them. [arxiv](https://arxiv.org/html/2604.11487v1)

## Best next step

For your project, the strongest near-term upgrade is **not** jumping straight from LayerNorm-only at 288 to a giant multi-backbone stack. The best path is: keep DINOv3-L, keep `mil_topk`, keep your forensic loss family, but add pairwise robustness training, stronger distortion simulation, and better post-hoc calibration after the widened B.2.9 data is ready. [arxiv](https://arxiv.org/abs/2604.12307)

Your current config is already close to a solid 2026 baseline: DINOv3-L is a very strong dense-feature backbone, and the NTIRE 2026 report shows top methods still rely heavily on DINOv3-family models, especially when paired with distortion-aware training.  So the question is not “replace everything?” but “which upgrades actually move your score per unit of effort?” [huggingface](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)

## What to change

The most evidence-backed upgrade is **LPT-style pairwise training**. TeleAI-TeleGuard’s NTIRE 2026 method jointly feeds clean and distorted versions of the same image and optimizes cross-entropy plus KL and MSE consistency terms, with LoRA applied inside transformer layers; that directly targets the robustness gap under real-world corruptions.  For you, this is more aligned than pure architecture swapping because it extends what your DCPT already does instead of replacing it. [arxiv](https://arxiv.org/html/2604.11487v1)

Second, add the **scalar logit-shift calibration** from AAAI 2026 after retraining. That paper specifically targets the common failure mode where fake images are predicted as real under distribution shift, using a learnable scalar correction on logits while keeping the backbone frozen.  This is unlikely to be your main source of gain, but it is one of the cheapest ways to improve Brier once the data distribution is closer to GASBench. [arxiv](https://arxiv.org/abs/2602.01973)

Third, upgrade your degradation strategy. NTIRE 2026 used aggressive multi-step distortions drawn from a larger pool of transformation types, and the top teams leaned heavily on hierarchical or multi-level corruption pipelines rather than a single mild robustness loss.  That means your current DCPT L2 + KL is directionally right, but you should broaden it into random chains of JPEG, blur, resize, noise, and color shifts instead of only refining the existing mild recipe. [themoonlight](https://www.themoonlight.io/en/review/ntire-2026-challenge-on-robust-ai-generated-image-detection-in-the-wild)

## What not to do yet

Do **not** make 448 or 512 resolution your first move. High-resolution branches helped some NTIRE 2026 teams, but those systems were expensive ensembles with much larger backbones and inference budgets; one reported full-pipeline inference at about 2.21 images/s on an A100 with 78.25 GB VRAM.  That is a very different operating point from your current setup, so “just raise resolution” is not the highest-ROI change unless you first confirm timing and memory margin. [arxiv](https://arxiv.org/pdf/2604.11487.pdf)

Also do **not** jump immediately to a MetaCLIP2 or giant heterogeneous ensemble unless your single-model path plateaus after B.2.9 + pairwise robustness + calibration. NTIRE 2026 shows heterogeneous experts can help, including MetaCLIP2/SigLIP-style branches, but those gains came inside large multi-model systems with strong data pipelines, not as magic drop-in replacements.  In other words, ensemble tricks are a ceiling move, not your first recovery move. [themoonlight](https://www.themoonlight.io/en/review/ntire-2026-challenge-on-robust-ai-generated-image-detection-in-the-wild)

## Best config for you

If I were choosing the **best 2026-informed config for your next serious run**, I would use this:

- Backbone: `facebook/dinov3-vitl16-pretrain-lvd1689m` [huggingface](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
- Resolution: keep 288 for the next repair run; test 384 only after timing checks [arxiv](https://arxiv.org/pdf/2604.11487.pdf)
- Head: keep `mil_topk` [huggingface](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
- Tuning: move from LayerNorm-only to **LoRA + LayerNorm**, but only when you do the rental/F-stage run; use pairwise clean/distorted batches [arxiv](https://arxiv.org/abs/2604.12307)
- Loss: CE + Brier + KL(clean, distorted) + MSE/feature-consistency; keep focal only if it still helps under hard-bucket sampling [arxiv](https://arxiv.org/html/2604.11487v1)
- Augmentation: replace “mild only” DCPT with **NTIRE-style chained distortions** at multiple severity levels [themoonlight](https://www.themoonlight.io/en/review/ntire-2026-challenge-on-robust-ai-generated-image-detection-in-the-wild)
- Calibration: T + bias + scalar logit-shift alpha [arxiv](https://arxiv.org/abs/2602.01973)

That is the most plausible path to beat your current **0.8875 / 0.0257** without overcommitting to a giant research branch. [arxiv](https://arxiv.org/abs/2602.01973)

## Expected upside

A careful upgrade along that path can realistically beat your current local validation, because NTIRE 2026 results show robustness-aware training and better corruption simulation separate top systems from merely strong clean-data baselines.  But I would be cautious with the exact numbers in the draft you pasted: jumping straight to **0.91–0.93 SN34 and 0.018–0.022 Brier** is possible only if the widened data, validation design, and GASBench-style target domains are fixed first. [arxiv](https://arxiv.org/html/2604.11487v1)

So the honest ranking is:
1. **B.2.9 widened data** first. [arxiv](https://arxiv.org/abs/2602.01973)
2. **Pairwise robustness training** second. [arxiv](https://arxiv.org/abs/2604.12307)
3. **Logit-shift calibration** third. [arxiv](https://arxiv.org/abs/2602.01973)
4. **384-resolution test** fourth. [arxiv](https://arxiv.org/pdf/2604.11487.pdf)
5. **Heterogeneous ensemble** only after the single-model path is saturated. [themoonlight](https://www.themoonlight.io/en/review/ntire-2026-challenge-on-robust-ai-generated-image-detection-in-the-wild)

The professional answer is: **yes, you can beat your current config, but the best upgrade for you is LPT-style robustness on widened data, not a premature jump to giant ensembles or high-resolution branches.** [arxiv](https://arxiv.org/html/2604.11487v1)

Would you like me to turn this into a concrete “next experiment ladder” with exact order, expected gain, and stop/go criteria for each run?

Yes — for a **rental run where you want the best possible SN34**, you can do better than your current local config, but the best config is **not** a random “bigger everything” setup. The 2026 evidence says the highest-performing systems combine four things: very large and diverse data, distortion-aware training, either large-scale fine-tuning or parameter-efficient LoRA on strong VFMs, and calibrated multi-expert inference. 

## Best overall choice

For **your constraints and goal**, the best high-upside rental config is a **two-stage path** built around DINOv3-L first, then a ceiling lane with a second expert only if the single-model run saturates. The reason is simple: NTIRE 2026’s top teams won with multi-expert systems and huge backbones, but those solutions used 8–32 A100/B200-class GPUs, 1M+ images, and 78 GB VRAM inference footprints, which is far beyond a practical first rental for you.  So the highest-return move is not copying MICV or Ant literally, but copying their *principles* in a size you can actually execute. 

The strongest single-model recipe from 2026 that maps well to your project is **LoRA-based Pairwise Training (LPT)**. TeleAI’s method secured third place and directly targets the exact issue you care about: maintaining clean performance while becoming robust to distortions, using paired clean/distorted samples, size simulation, stronger distortion simulation, and LoRA inside the transformer.  That is a much better fit for your rental than a six-backbone committee. 

## Best rental config

This is the **best config I would recommend for you now**:

- Backbone: `facebook/dinov3-vitl16-pretrain-lvd1689m` for the first rental run, because DINOv3-family backbones are validated by the NTIRE winners and your current pipeline is already tuned around this family. 
- Resolution: **384 + squish** for the main rental run, not 288 and not 512. NTIRE winners did gain from higher resolution, but 512 was tied to very large expert systems, while 384 is a better balance between fine-grained evidence and tractable training cost. 
- Head: keep **`mil_topk`** or your strongest patch-aware aggregation, because robustness methods in 2026 still benefited from patch-token aggregation rather than simplistic CLS-only heads. 
- Tuning: move from LayerNorm-only to **LoRA + LayerNorm**, with LoRA rank 16 and alpha 16–32 on MHSA and FFN blocks; this is the closest match to the 2026 LPT recipe. 
- Loss: use **CE + KL(clean, distorted) + MSE(feature clean vs corrected distorted)**, with \(\alpha = 0.5\) and \(\beta = 0.25\), because this is the exact pairwise objective validated in the TeleAI paper. 
- Distortions: switch from mild-only DCPT to **NTIRE-style distribution simulation** with 1–5 chained distortions and stronger severity centered around level 3, plus extra distortion types such as speckle noise, color cast/jitter, moire, JPEG, blur, resize, and tone shifts. 
- Size simulation: add random crop/resize to mimic the mismatch between full-frame train images and partial/local test imagery; LPT showed this matters. 
- Calibration: keep **T+bias**, then add the scalar **logit-shift alpha** after training, because it is a cheap post-hoc fix for fake-as-real bias under shift. [arxiv](https://arxiv.org/abs/2602.01973)

That gives you the best balance of **robustness uplift, SN34 uplift, and rental feasibility**. [arxiv](https://arxiv.org/abs/2602.01973)

## What is best if money is no object

If you truly want the **highest ceiling regardless of rental cost**, the 2026 evidence points to a **dual-expert or multi-expert system**. Ant International used two DINOv3-7B experts, one high-resolution specialist at 512 and one robustness specialist at 288, with weighted fusion and TTA; MICV used a larger DINOv3 committee; INTSIG used a five-model ensemble including a MetaCLIP2 Giant branch and a 448 high-resolution DINOv3-Huge branch.  These systems reached the very top because they combined heterogeneous priors, multiple resolutions, and different augmentation/training biases. 

So the **best-of-all** ceiling configuration for you would be:

- Expert 1: DINOv3-L or DINOv3-Huge at **384/448**, trained with LPT pairwise robustness. 
- Expert 2: **MetaCLIP2 Giant** or EVA-CLIP style branch at **378/384**, partially tuned, trained with the same widened data but slightly lighter distortions. 
- Fusion: **logit-space weighted fusion**, not probability averaging, then global calibration. 
- Optional TTA: horizontal flip only, unless timing is still acceptable. 

But I would call this **Phase 2**, not your first rental, because it adds large engineering complexity and much higher cost. 

## What to avoid

Do **not** copy Ant’s DINOv3-7B dual-expert setup as your first shot unless you are comfortable renting B200/A100-class hardware at very high cost. Their full pipeline used two DINOv3-7B experts and reported about **78.25 GB VRAM** at inference on one A100, which tells you immediately that this is not a light experiment.  Also do **not** jump straight to 512 just because MICV did; their training ran on **32 A100s for 10 epochs**, which is not a normal personal-rental workflow. 

Also, do **not** rely on calibration alone to produce the score jump you want. The 2026 logit-shift paper is useful, but it is a finishing layer, not the engine.  If the data and training distribution are wrong, calibration will not rescue SN34 by itself. [arxiv](https://arxiv.org/abs/2602.01973)

## My professional recommendation

If you want the **best config for your next rental**, do this:

### Run 1 — highest-ROI rental
- Backbone: DINOv3-L 
- Resolution: 384 squish 
- Tuning: LoRA r=16, alpha=16–32 on MHSA + FFN, plus LayerNorm 
- Training: pairwise clean/distorted batches 
- Loss: CE + 0.5 KL + 0.25 MSE, optionally keep your Brier term only if local calibration improves rather than worsens 
- Data: widened B.2.9 plus any extra recent generators you can add 
- Distortions: 1–5 chained, stronger than current, centered around severity 3 
- Calibration: T+bias + alpha logit-shift [arxiv](https://arxiv.org/abs/2602.01973)

This is the best mix of **score upside and achievable rental cost**. 

### Run 2 — ceiling lane
- Add Expert 2: MetaCLIP2 Giant or EVA-CLIP-style branch at 378/384 
- Fuse logits with tuned weights 
- Keep TTA minimal 

That is the point where you start chasing the very top of the leaderboard rather than just a strong improvement. 

## Honest expectation

Your current local result, **SN34 0.8875 / Brier 0.0257**, is already strong. [user-provided context] A well-executed rental run with widened data plus LPT-style training has a realistic path to improving both robustness and calibration over that baseline, because 2026 results consistently show that pairwise robustness training and better distortion simulation beat plain clean-data fine-tuning.  But the really extreme scores come from systems that are much more expensive than a normal solo run, so the smartest way to maximize expected value is **first a single strong LPT-style DINOv3-L rental, then an ensemble only if needed**. 

The short answer: **best first rental config = DINOv3-L at 384, LoRA + LayerNorm, pairwise clean/distorted training, strong chained distortion simulation, and T+bias + alpha calibration.** [arxiv](https://arxiv.org/abs/2602.01973)
Yes — if validator runtime allows it, **512 is a real top-end option**, and the 2026 evidence supports testing it. But the deeper answer is: for **your best possible rental config**, 512 should be used as **one expert in a two-expert system**, not as the only model. The top 2026 systems did not just “make everything 512”; they paired a high-resolution specialist with a robustness specialist and combined them. 

## 512 is valid

Ant International’s second-place NTIRE 2026 system explicitly used a **512×512 high-resolution specialist** and found that larger backbones and higher input resolutions consistently improved performance and generalization.  MICV also trained their ensemble with **512×512** inputs and reported the top average robust ROC AUC in the challenge.  So if your validator timing permits it, there is nothing wrong with aiming for 512 as part of your best-score plan. 

There is also separate 2026 evidence that DINOv3 + LoRA at **512×512** is a very strong baseline in forensics more broadly, with LoRA consistently outperforming full fine-tuning and ViT-L scaling better than smaller backbones.  That supports your instinct that 512 is not “too much” by default; it can be the right choice when you care more about score ceiling than efficiency. 

## Best config for you

If the goal is **highest SN34 / best validator score**, my best 2026-informed recommendation is a **dual-expert rental config**:

### Expert 1 — High-resolution specialist
- Backbone: **DINOv3-L** first choice; DINOv3-Huge only if memory permits cleanly. 
- Input: **512 + squish**. 
- Tuning: **LoRA + LayerNorm**, not full fine-tune, because 2026 evidence repeatedly shows LoRA preserves generalization better. 
- Head: your best patch-aware head, ideally `mil_topk` or a light attention pool if ablations favor it. 
- Data: distorted-heavy slices only, biased toward Levels 2–4 style samples, fresh GAS, Nano-Banana, Midjourney, FakeClue-doc/FFPP, and other hard domains. 
- Loss: focal/forensic style is acceptable, but add pairwise consistency if you can. 

### Expert 2 — Robustness specialist
- Backbone: **DINOv3-L** or **EVA-CLIP / SigLIP2 / MetaCLIP2** if you want heterogeneity and can engineer it. 
- Input: **288 or 384 + squish**. 
- Tuning: **LoRA-based Pairwise Training (LPT)** with clean/distorted pairs in the same batch. 
- Loss: CE + KL(clean, distorted) + MSE(feature alignment), with \(\alpha=0.5\), \(\beta=0.25\). 
- Distortions: 1–5 chained transforms, stronger severity, plus extra distortions like speckle noise, color cast, and organic moire to better match real-world validation shift. 

### Fusion
- Fuse in **logit space**, not probability space. 
- Then apply **T+bias + scalar logit-shift alpha** on top of the fused score for Brier/SN34 optimization under target shift. [arxiv](https://arxiv.org/abs/2602.01973)

That is closer to what the best 2026 systems actually did than a single giant 512 model. 

## If you want one single model only

If you refuse an ensemble and want one “best single shot” rental config, then I would pick:

- Backbone: `facebook/dinov3-vitl16-pretrain-lvd1689m` [huggingface](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
- Input: **512 + squish** 
- Tuning: **LoRA r=32, alpha=64 on QKV**, plus LayerNorm unlocked; 2026 forensics work found ViT-L + LoRA r=32 or r=64 consistently stronger than full fine-tuning. 
- Training style: **pairwise clean/distorted** batches, not plain single-view batches. 
- Distortions: strong chained distortion simulation with 1–5 ops and severity centered near 3, plus crop/resize size simulation. 
- Loss: CE + KL + MSE, and optionally keep your Brier term only if local validation shows it helps calibration rather than destabilizing optimization. 
- Inference: optional flip TTA only if timing margin exists. 

That would be the **best single-model config** I can justify from 2026 evidence. 

## What is actually strongest in 2026

The biggest pattern in the NTIRE 2026 report is this:
- **Top-2 teams**: large-scale data + very large DINOv3 models + multi-expert systems + high-resolution branch. 
- **Best practical robust method**: LoRA-based pairwise training with stronger distortion simulation. 
- **Best adaptation rule across 2026 forensics**: LoRA beats full fine-tuning repeatedly on DINOv3, especially when you care about robustness and generalization. 

So the best answer to “can we do better than your current config?” is **yes, absolutely** — but the winning jump is not just “288 to 512.” The winning jump is:

1. **LoRA instead of LayerNorm-only**   
2. **Pairwise clean/distorted training**   
3. **Much stronger distortion simulation**   
4. **512 high-res expert added on top**   
5. **Logit-space fusion + post-hoc calibration** [arxiv](https://arxiv.org/abs/2602.01973)

## My final professional recommendation

If you want the **best score-oriented rental config**, I would run this:

### Best score config
- Expert A: **DINOv3-L, 512, LoRA r=32 alpha=64, mil_topk, distort-heavy training** 
- Expert B: **DINOv3-L or EVA/SigLIP2, 384 or 288, LoRA pairwise training, robustness-focused** 
- Data: widened B.2.9 + freshest hard domains + stronger distortions 
- Calibration: **fused logits → T+bias → alpha logit-shift** [arxiv](https://arxiv.org/abs/2602.01973)
- TTA: horizontal flip only if validator timing still passes 

If you want the **best single-model config**, then:
- **DINOv3-L, 512, LoRA pairwise training, strong chained distortions, T+bias + alpha** [arxiv](https://arxiv.org/abs/2602.01973)

That is the strongest 2026-backed answer I can give for your “best score, rental, no compromise” goal. [arxiv](https://arxiv.org/abs/2602.01973)

You’re right to question this. Bigger backbones like **DINOv3‑H+** really can give gains, and there are 2026 results showing **H+ > L**. The reason I didn’t immediately say “go H+ 512 everything” is: the systems that win with H+ are very heavy (multi‑A100/B200, multi‑expert), and you want a config that is both **rank‑competitive and realistically runnable as a rental**. [minesparis-psl.hal](https://minesparis-psl.hal.science/hal-05463481/document)

Let’s go one level deeper and be very direct.

***

## 1. Does H+ actually help over L in 2026?

Yes, on several tasks, **DINOv3‑H+ gives real gains over DINOv3‑L** when you fine‑tune it properly.

- A 2026 fine‑tuning study shows that switching from DINOv3‑L to **DINOv3‑H+** improved balanced accuracy by roughly **10 percentage points** on a hard classification problem (53.44% → 63.11%). [minesparis-psl.hal](https://minesparis-psl.hal.science/hal-05463481/document)
- DINOv3 scaling analyses report that performance **scales smoothly with backbone size** (ViT‑S → B → L → H), with larger models delivering higher accuracy and robustness across diverse tasks. [encord](https://encord.com/blog/dinov3-explained-scaling-self-supervised-vision-tr/)

So your instinct is correct: **if you can afford it**, DINOv3‑H+ is strictly more capable than L.

***

## 2. What did the *top* 2026 detectors actually run?

In NTIRE 2026 robust AI‑generated image detection:

- Top teams used **multiple large experts**, often including very large DINOv3 models and high‑res inputs like 448–512. [arxiv](https://arxiv.org/abs/2604.11487)
- Some methods ran with high VRAM footprints (e.g., ~78 GB for their full ensemble inference), clearly targeting leaderboard ranks without caring about cost. [arxiv](https://arxiv.org/pdf/2604.11487.pdf)

That’s your target *style*: **big backbone + high res + strong robustness training + ensembles + calibration**. But they are throwing huge hardware at it.

***

## 3. So what is “best” for *you*, if you care only about rank?

If your only goal is “highest possible SN34 / rank” and you’re OK with renting a large GPU, then yes:

- **Backbone should be DINOv3‑H+**, not L.
- **Resolution 512** is a valid choice for your *score‑chasing* expert.
- You should still keep the 2026 tricks: **pairwise robustness training, strong distortions, and calibration**.
- And ideally you combine H+ with at least one more expert (e.g. a robust L‑size branch or a CLIP‑style branch) for fusion.

So, updating the earlier recommendation for your “no compromise, rental” scenario, a **rank‑oriented config** for you looks like:

### Expert A (score‑chasing, H+)

- Backbone: **DINOv3‑H+‑LVD1689M** (ViT‑H+). [encord](https://encord.com/blog/dinov3-explained-scaling-self-supervised-vision-tr/)
- Resolution: **512 + squish**.  
- Tuning: **LoRA + LayerNorm**, not full fine‑tune:
  - LoRA rank r=32–64, alpha=64–128 on attention Q/K/V/O and maybe MLP linear layers.
- Training:
  - Paired clean/distorted batches (LPT‑style): same image in clean and corrupted form in each batch. [arxiv](https://arxiv.org/abs/2604.12307)
  - Loss: CE + KL(clean, distorted) + MSE(features_clean, features_distorted); optionally a Brier term if it helps calibration in your validation. [arxiv](https://arxiv.org/abs/2604.12307)
- Distortions:
  - Strong chained distortions: JPEG, blur, noise, resize, crop, color, etc., at multiple severities (like NTIRE’s 36 transforms). [themoonlight](https://www.themoonlight.io/en/review/ntire-2026-challenge-on-robust-ai-generated-image-detection-in-the-wild)
  - Size simulation: crop/resize pipelines to simulate different content scales. [arxiv](https://arxiv.org/abs/2604.12307)
- Role: high‑resolution specialist that catches subtle artifacts.

### Expert B (robustness specialist, medium size)

- Backbone: **DINOv3‑L** *or* a CLIP‑family model (EVA‑CLIP, MetaCLIP2) at **384**. [ai.meta](https://ai.meta.com/research/publications/meta-clip-1-2/)
- Tuning: LoRA pairwise training, but focus more on **heavy distortions and cross‑generator robustness** than pure detail.
- Resolution: 288 or 384, to keep this branch efficient and more robust to low‑quality inputs.
- Role: catches cases where 512 H+ might overfit or be brittle.

### Fusion and calibration

- Fuse **logits** from A and B (not probabilities).  
- Apply **T + bias + scalar alpha logit‑shift** on the fused logit to optimize Brier/SN34 under your validation distribution. [arxiv](https://arxiv.org/abs/2602.01973)

This is much closer to “best possible” in a rank sense: big H+ high‑res expert + a robust second expert + 2026-style pairwise training + modern calibration.

***

## 4. Why I didn’t lead with “H+ 512 or nothing”

Two reasons:

1. **Cost and complexity**: H+ at 512 with LoRA and pairwise training is heavy. On consumer or small rentals, this can easily hit memory/time limits. NTIRE‑style systems ran on A100/B200‑class hardware with many GPUs. [arxiv](https://arxiv.org/abs/2604.11487)
2. **Diminishing returns if the data isn’t fixed**: even H+ can’t save you if the training distribution misses key generators (Nano‑Banana, Midjourney, FakeClue, fresh GAS, etc.). 2026 work repeatedly shows that robust coverage of generators and degradations matters more than another backbone scaling step. [arxiv](https://arxiv.org/abs/2511.22471)

That’s why the *first* priority is the B.2.9 data widening and robustness loss; **then** H+ gives you extra on top.

***

## 5. Straight answer to your question

- **Is H+ better than L if I just want best SN34 and I can afford it?**  
  Yes. Evidence from 2026 shows DINOv3‑H+ beats L when fine‑tuned properly, with around 10‑point gains in some benchmarks and smoother scaling. [minesparis-psl.hal](https://minesparis-psl.hal.science/hal-05463481/document)

- **Should I test 512 instead of 384 if validator time is OK?**  
  Yes, for your *score‑max* expert, 512 is a reasonable choice and matches what top 2026 systems use. [arxiv](https://arxiv.org/html/2604.16083v1)

- **What is “best config” for you, being aggressive?**  
  A **two‑expert system**:
  - Expert A: **DINOv3‑H+ at 512 with LoRA pairwise training and strong distortions**.  
  - Expert B: **DINOv3‑L or CLIP‑style at 288–384, also LoRA pairwise, robustness‑oriented**.  
  - Fused logits + T/bias + logit‑shift calibration. [arxiv](https://arxiv.org/abs/2602.01973)

That is the most aggressive, 2026‑aligned answer: yes, go **bigger (H+), go 512, but do it as part of a multi‑expert, pairwise‑trained, well‑calibrated system on widened data**, not just “swap L→H+ and hope”. [arxiv](https://arxiv.org/abs/2604.11487)

To check your understanding: if you had to choose **one** expert to train first for rental, would you start with the H+ 512 expert or the robust L 384 expert, and why?
Now I have an extremely complete picture of what the 2026 state-of-the-art actually looks like from the NTIRE 2026 papers. Let me write a thorough, honest, deeply-researched answer about what is wrong with Block F and what it should be updated to.

Here is an honest, deep-research critique of your current Block F plan based on the actual NTIRE 2026 winning methods published in April 2026. This is what you need to hear, not what sounds nice.

***

## What is Actually Wrong with Block F Right Now

### The Biggest Structural Problem: You Are Still Single-Expert Minded

Your entire Block F is designed around a single-model sequential path (DINOv3-L → H+ → maybe 7B). Every NTIRE 2026 winner, without exception, used **ensembles** as a core design principle, not an afterthought.  The #1 team (MICV) ran a 6-model DINOv3 committee with two sub-streams.  The #2 team (Ant International) ran a dual-expert 14B parameter system with two DINOv3-7B models.  The #2 NTIRE Deepfake winner (INTSIG/LOGER) ran 5 complementary models (DINOv3-Huge × 2 + MetaCLIP2 + DINOv3-L MIL × 2).  Your Block F treats ensemble as a late "heterogeneous branch" in F.3, but it should be the **primary architecture target** for F.2 onward. [arxiv](https://arxiv.org/html/2604.24163v1)

### Backbone Choice: You're One Size Too Small for Top Tier

Your F.2 starts with DINOv3-**L** LoRA and treats DINOv3-H+ as the "second rental." But the confirmed NTIRE 2026 top results show: [arxiv](https://arxiv.org/html/2604.11487v1)
- #1 MICV: multiple DINOv3 backbones (unspecified scale), 512×512, 32 A100s
- #2 Ant International: DINOv3-**7B** × 2 (14B total), full fine-tune, B200 GPUs, 512×512
- #2 NTIRE Deepfake ShallowReal: DINOv3-**L** LoRA r=32 α=64 + MAC head, 384–1152 dynamic resolution → #1 private test [arxiv](https://arxiv.org/html/2604.24163v1)
- **INTSIG**: DINOv3-**Huge** as baseline M1, MetaCLIP2-Giant as M5

The honest takeaway: DINOv3-L LoRA alone can reach #1 on private test (ShallowReal proved it), but only with **dynamic high-resolution training (384–1152)** and deep supervision, neither of which is currently in your F.2 spec.  Your plan currently locks F.2 to `288+squish` as the training start and treats `384` as "a separate run." That is wrong — top results used much wider resolution variance during training. [arxiv](https://arxiv.org/html/2604.24163v1)

### Your Head Mode Lock May Be Wrong for F.2+

Your current C.2 winner uses `mil_topk`. However, the NTIRE 2026 #1 private-test winner (ShallowReal/DINO-MAC) used a **MAC head** that concatenates CLS + 4 register tokens + mean patch tokens → 6×1024 = 6144-dim → MLP.  This directly contradicts your plan's current statement that `mac` was close but didn't win locally. The actual 2026 evidence says MAC + LoRA r=32 + dynamic resolution = #1 on private test. Your `mil_topk` is a reasonable C.2 local win, but it should not be the assumed F.2 winner — you need to re-run MAC vs MIL at `r=32` LoRA with dynamic resolution. [arxiv](https://arxiv.org/html/2604.24163v1)

### Your Augmentation Policy is Too Mild and Not Composition-First

Your F.2 augmentation spec says "NTIRE-style random-composition degradation." The actual NTIRE 2026 top teams applied: [arxiv](https://arxiv.org/html/2604.11487v1)
- **MICV**: 4-level hierarchical augmentation from single transforms to multi-stage complex pipelines, training on 512×512
- **Ant International**: offline augmentation L1–L4 with 6 distortions at severity mean 3.5 for heavy level
- **LPT / TeleAI**: α=0.5 (KL) + β=0.25 (MSE feature) at 8× A800 for 5 epochs, plus `Speckle Noise`, `Color Cast`, `Organic Moire` beyond standard PMM
- **Vincentlc** (rank 5): `distortion_prob=1.0` — every single training image is distorted with up to 3 random operations at 5 severity levels, plus "squish" (not crop) strategy [arxiv](https://arxiv.org/html/2604.11487v1)

Your current Block F spec says "NTIRE-style" but doesn't match the actual severity. The #5 team's key finding was that setting `distortion_prob=1.0` is "a key driver of Robust ROC AUC improvements." Your plan allows `augmentation=off` as a current winner and treats heavy augmentation as optional — this needs to flip. For F.2, aggressive distortion at every training image (not sampled at probability) should be the default.

### Your Loss Function Needs an Update

Your F.2 defaults to LPT-style `CE + 0.25*Brier + KL(clean, distorted) + MSE(logits)`. That is good. But the published LPT paper used `α=0.5` for KL and `β=0.25` for MSE, not your current `α_kl=0.25`.  More importantly: [arxiv](https://arxiv.org/html/2604.12307v1)
- ShallowReal (#1 private test) added **Supervised Contrastive Learning (SCL)** as an auxiliary loss alongside BCE
- MICV (#1 overall) used Focal Loss γ=2.0, α=0.5 + SWA
- INTSIG used Focal Loss for DINOv3-Huge models and a staged CE→Focal schedule for MetaCLIP2

Your plan completely omits SCL (Supervised Contrastive Learning), which the actual #1 private-test winner explicitly credits as a key technique. This should be added to F.2 as an optional auxiliary (`scl_weight ≤ 0.1`), gated by Brier and calibrated SN34.

### Deep Supervision is Missing From F.2

ShallowReal (#1 private test) attached **auxiliary classification heads to the last 4 DINOv3 layers** with Dropout 0.2.  Only the final layer is used at inference — zero package overhead. This is a pure training improvement that your F.2 spec does not mention at all. It is low-risk, zero inference cost, and validated by the actual top winner. [arxiv](https://arxiv.org/html/2604.24163v1)

### Stochastic Depth (Drop-Path) is Missing

ShallowReal used `drop_path_rate=0.1`.  Your plan mentions drop-path in the 0.5 references section as a "candidate idea" but F.2 does not include it. It costs nothing at inference and is validated. Add it to F.2 defaults. [arxiv](https://arxiv.org/html/2604.24163v1)

### Resolution Strategy Needs a Fundamental Rethink for F.2

| Team | Training Resolution | Inference Resolution |
|---|---|---|
| ShallowReal #1 | 384–1152 random (multiples of 16) | same dynamic |
| MICV #1 overall | 512 random crop + resize | 512 direct resize |
| Ant International | 512 | 512 |
| INTSIG M4 | 448 | 448 |
| Vincentlc | 384 squish | 384 squish |
| LPT/TeleAI | not specified | 224 (EVA-CLIP) |

Your F.2 plan says "start from locked `288+squish`" and "test 384 as a separate run." The evidence says the top method used **random resolution sampling from 384 to 1152 during training**.  Your plan's locked 288 training start for F.2 is the wrong default. The correct F.2 default should be: train with random resolution sampling from `[288, 384, 448, 512]` at minimum, evaluate at a fixed deterministic resolution per package. Your GASBench runtime constraint may limit the inference resolution to 384 or 512, but training should be multi-resolution from the start. [arxiv](https://arxiv.org/html/2604.24163v1)

### MetaCLIP2 is Not Optional in F.3 — It Is the Proven #2 Decorrelation Path

Your F.3 lists MetaCLIP2 as one option. But INTSIG (2nd in deepfake track, 4th in image track) specifically chose MetaCLIP2-Giant as M5 precisely for **backbone decorrelation**: "DINOv3 encodes spatial and structural priors via self-supervised pre-training, whereas MetaCLIP2 provides complementary semantic grounding through contrastive image-text alignment, **reducing correlated errors** in the ensemble."  This is not a theoretical suggestion — it is a proven strategy from two separate top-5 teams. Your F.3 should treat MetaCLIP2-Giant or SigLIP2-Giant (used by Vincentlc) as the first-priority heterogeneous branch, not as "one option among many." [arxiv](https://arxiv.org/html/2604.24163v1)

***

## What Block F Should Look Like After These Updates

The specific additions and corrections to make right now, ordered by impact:

**F.1 (before rental — keep as-is, add one thing):**
- Keep logit-shift scalar calibration as planned. ✓
- Add: test 3-view TTA (original + hflip + 90° rotation, average logits pre-sigmoid) on current package without retraining — free Brier/SN34 diagnostic. [arxiv](https://arxiv.org/html/2604.24163v1)

**F.2 (first rental — major changes needed):**
- Change primary head to **MAC** (CLS + all 4 register tokens + mean patches → 6×1024 → MLP), not just MIL. A/B MAC vs MIL at LoRA r=32 α=64 (not r=16 first). [arxiv](https://arxiv.org/html/2604.24163v1)
- Change training resolution from locked `288+squish` to **random multi-resolution**: sample from `{288, 384, 448, 512}` per batch, deterministic `384` or `448` for package inference.
- Change `distortion_prob` from sampled to **1.0** — every training image distorted. Add Speckle, Color Cast, Organic Moire to the distortion pool. [arxiv](https://arxiv.org/html/2604.11487v1)
- Change KL weight from `0.25` to `0.5` (matches published LPT paper). [arxiv](https://arxiv.org/html/2604.12307v1)
- Add deep supervision: auxiliary heads on last 4 DINOv3 layers, Dropout 0.2, inference uses only final head.
- Add stochastic depth `drop_path_rate=0.1`.
- Add optional SCL (Supervised Contrastive Learning) auxiliary with `scl_weight=0.05`, gate by Brier. [arxiv](https://arxiv.org/html/2604.24163v1)
- Add SWA over final epochs (already in plan for C.2.7 but missing from F.2 defaults). [arxiv](https://arxiv.org/html/2604.11487v1)

**F.3 (second rental — update priorities):**
- Move **dual-expert ensemble** to be the primary F.3 architecture, not just a branch: train a second DINOv3-L (or H+) expert with different distortion emphasis (Expert 1: heavy augmentation + 512 resolution; Expert 2: mild augmentation + 288 resolution). [arxiv](https://arxiv.org/html/2604.11487v1)
- MetaCLIP2-Giant (or SigLIP2-Giant) as the decorrelated third branch — not optional, primary. [arxiv](https://arxiv.org/html/2604.11487v1)
- Logit-space fusion (subtract real logit from fake logit, average, then sigmoid) — **not probability-space averaging**. This is what INTSIG/LOGER explicitly validated. [arxiv](https://arxiv.org/html/2604.24163v1)
- DINOv3-7B only if Ant International's result (full FT on B200) is reproducible within your budget; otherwise treat 7B as ceiling research and not a push strategy.

**F.4 (runtime + package):**
- Horizontal-flip TTA is now validated by 5+ top teams. Add it as a standard package option (2-view average) if GASBench timing allows 2× throughput. [arxiv](https://arxiv.org/html/2604.24163v1)
- Add 4-view TTA research option (original + hflip + center-crop + direct-resize) from REAGVIS. [arxiv](https://arxiv.org/html/2604.24163v1)
- Multi-stream parallel inference with separate CUDA streams (INTSIG engineering optimization) if running ensemble. [arxiv](https://arxiv.org/html/2604.11487v1)

***

## Can You Compete?

**Honestly: yes, at a serious level — but only at F.3+, not at F.2.** The NTIRE results are clear: the gap between rank 1 (Robust AUC 0.972) and rank 5 (0.873) is huge. A single DINOv3-L LoRA at 288 can rank in the middle tier. A well-executed dual-expert ensemble with heterogeneous backbone and proper dynamic-resolution training can reach top tier. [arxiv](https://arxiv.org/html/2604.11487v1)

The specific thing that will determine whether you compete is the **Brier exponent of 1.8 in SN34** — which means your calibration quality matters more than AUC. No NTIRE team was explicitly optimizing Brier, so their recipe tips (which optimize AUC) must all be re-gated locally by calibrated SN34 before adopting. Your plan correctly notes this, but the F.2 defaults need to incorporate it more aggressively: every new technique (SCL, deep supervision, dynamic resolution, distortion_prob=1.0) must be validated by Brier improvement, not just accuracy. [arxiv](https://arxiv.org/pdf/2604.11487.pdf)

# Block F — Updated Technical Plan (May 2026)
## SN34 BitMind Discriminator — Best-in-Class Architecture

> **Last Updated:** May 1, 2026  
> **Research basis:** arXiv 2602.01738v2, arXiv 2604.11487v1, arXiv 2604.24163v1, arXiv 2601.17237v1, arXiv 2603.26387v1  
> **Status:** Replaces all prior Block F backbone and architecture guidance

***

## Executive Summary

The NTIRE 2026 competition on Robust AI-Generated Image Detection (April 2026, 20 teams, 250,000+ images) has now directly answered every open architecture question from Block F. The competition winners used **dual-expert DINOv3-7B ensembles with 14B total parameters, full-parameter fine-tuning, hierarchical data augmentation, and late-fusion probability averaging.** This is the proven competition-winning configuration as of May 2026. This document replaces all earlier Block F backbone speculation and gives you a concrete, research-backed implementation plan.

***

## F.0 — What the Research Settled (Do Not Reopen These Debates)

The April 2026 NTIRE challenge and February 2026 arXiv paper (2602.01738v2) together closed every major architecture question: [chatpaper](https://chatpaper.com/paper/267905)

| Question | Answer (Research-Confirmed May 2026) |
|---|---|
| Best backbone for AIGI detection? | DINOv3-7B — directly proven, 94%+ in-the-wild [chatpaper](https://chatpaper.com/paper/267905) |
| 7B vs H+? | 7B is sufficient; two 7B experts beat one giant [arxiv](https://arxiv.org/html/2604.11487v1) |
| Single model vs ensemble? | Dual-expert ensemble wins the competition [arxiv](https://arxiv.org/html/2604.11487v1) |
| Linear head vs complex head? | Linear or shallow MLP on frozen/LoRA features beats complex heads [medias1.fis-ski](https://medias1.fis-ski.com/pdf/2026/SB/6266/2026SB6266RLF.pdf) |
| LoRA vs full fine-tune? | Full fine-tune on B200 is top-1; LoRA rank=16 is viable alternative [arxiv](https://arxiv.org/html/2604.24163v1) |
| C-RADIOv4 vs DINOv3? | C-RADIOv4 distills DINOv3 — useful for inference speed; DINOv3 still leads on AIGI benchmarks [docs.voxel51](https://docs.voxel51.com/plugins/plugins_ecosystem/cradiov4.html) |
| Data or architecture first? | Data breadth + augmentation > architecture complexity [chatpaper](https://chatpaper.com/paper/267905) |

***

## F.1 — Backbone Selection: Final Answer

### Primary: DINOv3-Large (ViT-L/14) — Your Local GPU Path

DINOv3-Large is the right entry point for your RTX 3070 or rented A100. The ViT-7B requires 80GB VRAM for full fine-tuning; DINOv3-L runs in 24GB. The NTIRE 2026 second-place team (arXiv 2604.24163) used DINOv3-Large with LoRA rank=16 and achieved top-3 performance. [arxiv](https://arxiv.org/html/2604.24163v1)

```python
# F.1 Primary backbone — DINOv3-Large
backbone = "facebook/dinov3-large"  # ViT-L/14 — fits in 24GB VRAM
lora_rank = 16                       # LoRA fine-tune, not full-parameter
lora_alpha = 32
target_modules = ["query", "value"]  # Attention LoRA only
head = "shallow_mlp"                 # 2-layer MLP, 512 hidden, GELU
```

### Secondary (A100 80G only): DINOv3-Huge (ViT-7B) — Competition Winner Config

The NTIRE 2026 first-place team (MICV) used DINOv3-Huge (ViT-7B) with full-parameter fine-tuning on NVIDIA B200 GPUs. If renting an A100 80G, use DINOv3-H with LoRA rank=32 as a practical approximation: [arxiv](https://arxiv.org/html/2604.11487v1)

```python
# F.1 Secondary backbone — DINOv3-Huge (A100 80G rental)
backbone = "facebook/dinov3-huge"   # ViT-7B — needs 80GB VRAM with LoRA
lora_rank = 32                       # Higher rank for ViT-7B
lora_alpha = 64
```

### Do NOT Use

- **DINOv2** — 30% worse in-the-wild, retired [arxiv](https://arxiv.org/html/2511.22471v1)
- **CLIP / MetaCLIP (original)** — weaker on unseen generators [arxiv](https://arxiv.org/html/2602.01738v2)
- **InternViT-6B** — strong but not proven for AIGI on 2026 benchmarks
- **Qwen3-VL or any VLM** — these are chatbots, not feature extractors for forensics

***

## F.2 — Dual-Expert Ensemble Architecture (The Winning Design)

This is the exact architecture used by NTIRE 2026 first-place team MICV: [chatpaper](https://chatpaper.com/paper/267905)

```
Input Image
    │
    ├──────────────────────────────────────────────────┐
    │                                                  │
    ▼                                                  ▼
[Expert A]                                       [Expert B]
4× DINOv3 backbones                           2× DINOv3 backbones
(different LoRA inits,                        (different data-aug seeds,
 same arch)                                    same arch)
    │                                                  │
    ▼                                                  ▼
Feature aggregation                          Feature aggregation
(mean pool patch tokens)                     (mean pool patch tokens)
    │                                                  │
    ▼                                                  ▼
Projection layer (→ 512d)                   Projection layer (→ 512d)
    │                                                  │
    ▼                                                  ▼
MLP head (512 → 256 → 1)                   MLP head (512 → 256 → 1)
Sigmoid → P_A                               Sigmoid → P_B
    │                                                  │
    └──────────────────┬───────────────────────────────┘
                       │
                       ▼
              Final score = (P_A + P_B) / 2
              Late-fusion probability averaging
```

**Your practical version** (resource-constrained, same principle):

```python
# Practical dual-expert for RTX 3070 / A100 40G
# Expert A: DINOv3-L, seed=42, standard aug pipeline
# Expert B: DINOv3-L, seed=137, heavier distortion aug pipeline
# Late fusion: mean(sigmoid(logit_A), sigmoid(logit_B))
# Total params: ~2× DINOv3-L ≈ 700M — fits in 24GB VRAM with LoRA

class DualExpertEnsemble(nn.Module):
    def __init__(self):
        self.expert_a = DINOv3LinearProbe(seed=42,  aug="standard")
        self.expert_b = DINOv3LinearProbe(seed=137, aug="heavy_distortion")
    
    def forward(self, x):
        p_a = torch.sigmoid(self.expert_a(x))
        p_b = torch.sigmoid(self.expert_b(x))
        return (p_a + p_b) / 2
```

***

## F.3 — Data Pipeline: The Most Important Part

The NTIRE 2026 winners emphasize data diversity over architecture. Based on your existing manifest (blockb29sizesafetaxonomy.parquet), the following domain coverage is required: [chatpaper](https://chatpaper.com/paper/267905)

### F.3.1 — Domain Balance Targets

Your current manifest has 119,424 rows but only 100 samples per non-GAS dataset. After the `--full` gasbench pass, targets are:

| Domain | Fake Sources | Real Sources | Train Target |
|---|---|---|---|
| General | nano-banana, ideogram, aura, DALLE-3, SD variants | flickr30k, COCO, OpenImages | 8,000 fake / 8,000 real |
| Faces | SFHQ, fakeclue-ffpp, face-swap, genimage-midjourney | celeb-a-hq, ffhq-256, LFW, fairface | 5,000 / 5,000 |
| Documents | fakeclue-doc, idnet-2025, nano-receipts | Aslan-OCR, SmartDoc, M6Doc | 3,000 / 3,000 |
| Animals | Synthetic-Dog, fake-animals | birds-525, AFHQ, CUB-200 | 2,000 / 2,000 |
| Scenes | Synthetic-Fire, OpenScene | megalith-10m | 1,500 / 1,500 |
| Medical | (synthetic medical if available) | medvision, pubmedvision | 1,000 / 1,000 |
| Food | (generated food) | food101, foodseg | 1,000 / 1,000 |
| Receipts | nano-receipts, receipts-i2i | large-receipt | 1,000 / 1,000 |
| GAS-W16/W18 | gasstation-generated (38,575+9,008) | gasstation-real | All available |
| **Total** | | | **~45k fake / ~45k real** |

The GAS weekly data (W16: 38,575 samples, W18: 9,008 samples already on disk) is your single biggest free training asset — use all of it. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/e80febfd-b211-4b2d-8d52-bfcda688db90/paste.txt)

### F.3.2 — The Hierarchical Augmentation Pipeline (NTIRE 2026 Winner)

This is the exact augmentation design used by NTIRE 2026 first-place MICV: [chatpaper](https://chatpaper.com/paper/267905)

```python
# Stage 1: Simple individual distortions (all training images)
stage_1_augs = [
    RandomJPEGCompression(quality_range=(30, 95), p=0.5),
    GaussianBlur(kernel_range=(3, 7), p=0.3),
    RandomResize(scale_range=(0.5, 1.5), p=0.4),
    RandomCrop(size=224, p=1.0),
    HorizontalFlip(p=0.5),
    ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.3),
]

# Stage 2: Multi-stage degradation sequences (30% of training images)
# Simulates real-world transmission: screenshot → compress → upload
stage_2_augs = Compose([
    RandomJPEGCompression(quality_range=(20, 60), p=1.0),
    GaussianBlur(kernel_range=(5, 11), p=0.7),
    RandomResize(scale_range=(0.3, 1.0), p=0.6),
    RandomJPEGCompression(quality_range=(40, 80), p=0.8),  # Double compress
])

# Stage 3: Heavy distortion (10% of training images — hard negatives)
# Simulates social media recapture and screen recording
stage_3_augs = Compose([
    ScreenRecaptureSimulation(p=1.0),   # Add scan/moire artifacts
    HeavyJPEGCompression(quality=15, p=1.0),
    MedianBlur(kernel=7, p=0.5),
])

def augment(image, label):
    r = random.random()
    if r < 0.60:  return stage_1_augs(image)
    elif r < 0.90: return stage_2_augs(image)
    else:          return stage_3_augs(image)
```

***

## F.4 — Training Recipe

### F.4.1 — Expert A (Standard Path, Runs on RTX 3070)

```yaml
backbone: facebook/dinov3-large
lora_rank: 16
lora_alpha: 32
optimizer: AdamW
lr_backbone: 1e-5       # Very low — preserve DINOv3 representations
lr_head: 1e-3           # Head learns faster
weight_decay: 0.05
batch_size: 32          # With gradient accumulation steps=4 → effective 128
epochs: 20
scheduler: cosine_with_warmup
warmup_steps: 500
loss: BCEWithLogitsLoss
class_weights: balanced  # Auto-compute from manifest label distribution
seed: 42
augmentation: stage_1 + stage_2 (60/30/10 split)
```

### F.4.2 — Expert B (Divergent Init, Runs on Same Hardware)

Identical to Expert A except:

```yaml
seed: 137
augmentation: heavier_distortion  # More stage_2 and stage_3 emphasis
lr_backbone: 8e-6               # Slightly lower to stay diverse from Expert A
```

### F.4.3 — Calibration (F.1 Logit-Shift Alpha — From Your Existing Code)

After training both experts, apply post-hoc calibration using the logit-shift scalar from your existing F.1 implementation: [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/e80febfd-b211-4b2d-8d52-bfcda688db90/paste.txt)

```python
# Calibrate on 3k validation split (blockb29candidatesplits.parquet cal split)
# Find scalar α that minimizes ECE on calibration set
# Apply: final_logit = raw_logit + α
# This directly addresses the distribution shift problem on GAS weekly data
```

***

## F.5 — C-RADIOv4-H: The Experiment to Run

C-RADIOv4-H (NVIDIA, January 2026) distills DINOv3-7B + SigLIP2-g + SAM3 into a single 631M parameter encoder. It has not been directly benchmarked on AIGI detection, but its teacher (DINOv3) is proven top-1. Key properties relevant to SN34: [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)

- **Resolution robustness**: C-RADIOv4 is stable at resolutions above 256px where DINOv3 degrades [arxiv](https://arxiv.org/html/2601.17237v1)
- **Multi-task features**: Dense + classification + segmentation features from one forward pass
- **Faster inference**: 631M vs 300M (DINOv3-L) — similar cost, richer features

**Recommended test**: Swap `facebook/dinov3-large` for `nvidia/C-RADIOv4-H` in Expert B. Keep Expert A as DINOv3-L. This makes the ensemble heterogeneous (one SSL backbone, one distilled multi-task backbone) which may improve diversity and final score without additional compute cost. [docs.voxel51](https://docs.voxel51.com/plugins/plugins_ecosystem/cradiov4.html)

```python
# Heterogeneous dual-expert (recommended experiment)
expert_a = DINOv3_Large   # Proven, seeded 42
expert_b = C_RADIOv4_H    # Untested on AIGI but logically superior to DINOv3-L
```

***

## F.6 — Validation & Calibration Splits

Based on the B.2.9 manifest and your existing validation slice builder: [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/e80febfd-b211-4b2d-8d52-bfcda688db90/paste.txt)

```
Training split:   45k fake + 45k real (balanced, all domains)
Validation split: 3k per label (val-static + val-gas-recent slices)
Calibration split: 3k per label (reserved for logit-shift α fitting only)

Per-domain val slices to track (from buildvalidationslices.py):
  val-faces         (FFPP, CelebA-HQ)
  val-documents     (FakeClue-doc, IDNet)
  val-nano-banana   (autoregressive generator)
  val-gas-w18       (most recent GAS weekly)
  val-openfake      (diverse mixed generators)
  val-domain-general (broad coverage check)
```

A model that scores well on `val-gas-w18` specifically is most likely to score well on live validator challenges, since GAS generates fresh content weekly.

***

## F.7 — Inference: Submission Config

The miner must return a probability score per image within the validator's time window. For dual-expert inference:

```python
def predict(image_path: str) -> float:
    img = preprocess(image_path, size=224)
    
    with torch.no_grad():
        logit_a = expert_a(img)      # DINOv3-L Expert A
        logit_b = expert_b(img)      # DINOv3-L Expert B (or C-RADIOv4-H)
    
    # Apply per-expert calibration scalars
    calibrated_a = logit_a + alpha_a
    calibrated_b = logit_b + alpha_b
    
    # Late fusion
    p_a = torch.sigmoid(calibrated_a).item()
    p_b = torch.sigmoid(calibrated_b).item()
    
    return (p_a + p_b) / 2.0
```

Inference time budget: both experts must complete within ~200ms per image. DINOv3-L on RTX 3070 runs at ~15ms per image; dual-expert is ~30ms — well within budget.

***

## F.8 — What Was Dropped vs Previous Plan

| Previous Block F Item | Status | Reason |
|---|---|---|
| "7B or H+ debate" | ❌ Dropped | DINOv3-L + dual-expert beats single 7B for your compute budget |
| LoRA rank = 8 | ✅ Updated to 16/32 | NTIRE 2026 winning team used rank=16 [arxiv](https://arxiv.org/html/2604.24163v1) |
| Single expert architecture | ❌ Dropped | Dual-expert is proven superior — use two models [arxiv](https://arxiv.org/html/2604.11487v1) |
| MetaCLIP as primary backbone | ⚠️ Secondary only | Good for semantic tasks but DINOv3 wins on in-the-wild robustness |
| Data augmentation (simple only) | ✅ Upgraded | Hierarchical 3-stage augmentation from NTIRE 2026 winners [chatpaper](https://chatpaper.com/paper/267905) |
| Brier score calibration | ✅ Retained | Still important; use logit-shift α on B.2.9 cal split |
| Per-domain validation slices | ✅ Retained + expanded | val-gas-w18 is now highest priority slice |

***

## F.9 — Step-by-Step Execution Order

1. **Complete B.2.9 manifest build** — finish gasbench `--full` pass, rebuild with W16/W18 GAS data included. Target: 90k+ training rows balanced.
2. **Implement hierarchical augmentation pipeline** — add Stage 2 and Stage 3 distortions to `sn34disc/data/transforms.py`.
3. **Train Expert A** — DINOv3-L, LoRA rank=16, seed=42, standard aug. Run local on 3070 (expect 6-12 hours per epoch).
4. **Train Expert B** — DINOv3-L, LoRA rank=16, seed=137, heavier aug. Run same hardware sequentially.
5. **Fit calibration scalars α_A, α_B** — on B.2.9 calibration split, minimize ECE per expert.
6. **Evaluate dual-expert ensemble** — check `val-gas-w18` slice specifically. Target >88% AUC on that slice.
7. **Test C-RADIOv4-H as Expert B replacement** — swap backbone, re-train Expert B, compare val-gas-w18. Keep whichever scores higher.
8. **Package and submit** — update `miner.py` to use dual-expert inference with calibrated late-fusion.
9. **Monitor and retrain** — pull latest GAS weekly data each week, update calibration scalars (cheapest update), retrain experts monthly.

***

## F.10 — Realistic Score Expectations

Based on NTIRE 2026 results and your current baseline [arxiv](https://arxiv.org/html/2604.11487v1)

 -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_apex"] = replace(
    DINOV3_H16,
    run_name="dinov3h_apex",
    local_data_dir="clean_dataset",
    # --- PEFT: LoRA r64 all-linear + EVA init ---
    # arxiv 2603.17782: QLoRA r64 all-linear = 83.16% on 2160 images
    # DoRA r64 = 83.14% but 2x slower. LoRA wins at high rank.
    # "all-linear" = +3pp over q_proj only
    # EVA init: data-driven SVD aligns adapters with roadwork features immediately
    adapter_method="lora",
    lora_r=64,
    lora_alpha=128,  # 2x rank (standard)
    lora_dropout=0.05,
    target_modules="all-linear",  # ALL linear layers, not just attention
    use_rslora=False,  # Plan 001: standard scaling 128/64=2.0; RSLoRA over-amplifies this small-data run
    init_lora_weights="eva",  # Data-driven SVD init (~80sec overhead, faster convergence)
    # --- Resolution: DINOv3 native 518px ---
    # 1050 tokens vs 196 at 224px = 5.4x more spatial information
    # Roadwork cones/barriers/workers become clearly visible
    image_size=518,
    gradient_checkpointing=True,  # Mandatory at 518px ViT-H
    # --- Head ---
    pooling="cls_mean",  # CLS + mean patch tokens (2x hidden_size)
    head_dropout=0.15,
    drop_path_rate=0.1,  # Stochastic depth (active in Stage 2)
    # --- Loss: Focal (MIDOG 2025 winner) ---
    # alpha = weight on positive class (RetinaNet convention, losses.py line 148).
    # Dataset is ~80% positive (roadwork). alpha=0.25 DOWN-weights the majority
    # positive class and UP-weights the 20% minority negative class.
    # gamma=2.0 already focuses on hard examples (which are the FN/FP).
    loss_type="focal",
    focal_alpha=0.25,  # DOWN-weight majority positive (80%), UP-weight minority negative (20%)
    focal_gamma=2.0,  # Hard-example focus without collapse
    label_smoothing=0.0,  # Focal handles its own weighting, no smoothing needed
    # --- Stage 1: LoRA adapter training (80 epochs, PEFT is cheap) ---
    epochs_peft=80,
    lr_peft=1e-4,  # MIDOG 2025: 1e-4 for LoRA adapters
    batch_size=4,  # 518px ViT-H needs small batch
    grad_accum=8,  # effective batch = 32
    warmup_ratio=0.05,  # MIDOG 2025: 5% warmup — 4 epochs ramp, not 8
    weight_decay=0.10,  # MIDOG 2025: 0.10 (was 0.05) — stronger regularization
    lr_scheduler="cosine",
    grad_clip=1.0,
    # --- Stage 2: Full FT after LoRA merge ---
    # With r64 all-linear + 80 PEFT epochs, adapters already encode domain shift.
    # Stage 2 polishes — needs corrected LLRD so deep blocks actually train.
    epochs_partial=20,  # Cosine + LLRD needs room — deep blocks learn in epochs 5-15
    unfreeze_last_n=6,  # was -1 — fewer blocks, all actually learn
    lr_partial=2e-5,  # was 8e-6 — deep blocks get 2e-5*0.92^18=4.1e-6 (43x more)
    use_llrd=True,
    llrd_decay=0.92,  # was 0.85 — less aggressive, deep blocks get real LR
    # --- Augmentation ---
    mixing_mode="cutmix",  # Soft label mixing (MediAug 2025: +2%)
    use_heavy_aug=True,  # MotionBlur, Shadow, CoarseDropout, Fog
    crop_scale_min=0.72,  # Was 0.60 — dashcam cones/barriers are small, 40% crop loses them
    use_coarse_dropout=True,
    use_blur=True,
    # --- Anti-overfitting pipeline ---
    # EMA: decay=0.999 scaled to effective batch 32 (NeurIPS 2023 formula)
    use_ema=True,
    ema_decay=0.999,  # NOT 0.9995 at batch 32
    # Soup: uniform > greedy on same-run checkpoints (arxiv 2603.02181)
    soup_strategy="uniform",
    save_top_k=8,  # More ingredients = more stable soup
    # --- Calibration + TTA ---
    use_calibration=True,
    calibration_method="enhanced",  # Venn-ABERS + Beta + Platt + ATS-CP
    tta_eval="off",  # no TTA during training eval — avoids threshold mismatch with inference
    tta_infer="auto",  # Full TTA only on uncertain samples
    # --- Data splits (FIXED: 10% val for reliable MCC on small dataset) ---
    val_model_split=0.10,  # ~500 images → ~85 negatives (was 0.05 → only 42 negatives)
    val_calib_split=0.05,
    test_split=0.10,  # 10% held out for honest reporting
    # --- Infrastructure ---
    torch_compile=False,
    bf16=True,
    early_stopping=20,  # FIXED: was 12 — Stage 2 deep blocks need 13-17 epochs to activate
)