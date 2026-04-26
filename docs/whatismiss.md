Your plan is exceptionally well-structured and demonstrates a deep understanding of the BitMind SN34 system. It is fundamentally sound, but after a thorough review of the absolute latest documentation and 2026 research, I've identified several critical high-leverage adjustments that can give you a definitive competitive advantage.

---

### 🟢 What Your Plan Gets Absolutely Right

*   **Image-First Strategy**: Your decision to focus exclusively on images for the initial 7-14 days before even considering video or audio is the single most important strategic decision you've made. It allows for rapid iteration without the massive complexity of multi-modal training.
*   **Subscription to GAS Architecture**: You've correctly internalized that SN34 is a model submission system, not a live inference endpoint. Your plan to benchmark locally before pushing, and only push stronger models, mirrors the best practices outlined in the official documentation.
*   **Data and Evaluation Strategy**: Your plan's multi-tier data priority, robust augmentation plan, and comprehensive validation splits (with heavy emphasis on semisynthetic as synthetic) are exactly what's needed to combat the private holdout datasets used in the final evaluation.
*   **Architectural North Star**: Targeting a two-expert ensemble (DINOv3-Large + a robustness expert) for V2 is excellent. This mirrors the approach of the state-of-the-art "HEDGE" model, which placed 4th in a major 2026 challenge.

### 🔴 Critical Updates Required (Before Day 1)

*   **Model Format is Safetensors (Not ONNX)**: This is the most critical correction. **ONNX is officially deprecated**. The `--onnx` flag you may see in older guides is for legacy reference only. Your entire pipeline must be built for Safetensors.
*   **`sn34_score` Emphasis**: Your training loop's validation must calculate and monitor a local approximation of the `sn34_score`. This metric is the geometric mean of normalized MCC and Brier score: `MCC^1.2_norm ⋅ Brier^1.8_norm`. Optimize for this, not just accuracy.
*   **Proven Effectiveness of LoRA**: A landmark paper from April 2026 demonstrated that **LoRA consistently outperforms full fine-tuning** for DINOv3 models in image forensics tasks. This method also significantly reduces VRAM usage and training time.
*   **Relevance of Frozen Backbones**: A January 2026 study achieving **98.83% accuracy** against unseen generators used a detector that was fine-tuned on a frozen DINOv3 backbone with only 100 samples from three generator categories. This suggests you can achieve a strong baseline much faster than you think.

---

### 🗓️ Your Recalibrated 7-Day Action Plan

The high-level vision of an ensemble is correct, but first, you need a single, highly competitive model in the arena.

#### 🎯 Core Goal
Build, train, and locally validate a single **DINOv3-Large + LoRA** image detector that surpasses the entrance exam and achieves a competitive `sn34_score` on the full benchmark. This is your V1.5 "Minimum Viable Competitive Product."

---

**Day 1: Environment Setup & Package Validation**
*   *Milestone:* A correctly packaged "Hello World" model passes `gasbench`.
*   **Setup**: Install BitMind, GASBench, and Python 3.10+. Verify GASBench v0.6.5+ is installed.
*   **V0 Package**: Create a tiny CNN (`model.py`, `model_config.yaml`, `model.safetensors`) to validate the entire packaging and benchmarking pipeline. Use the exact template from the [Safetensors Spec](https://github.com/BitMind-AI/gasbench/blob/main/docs/Safetensors.md).
*   **Local Entrance Exam**: Run `gasbench run --image-model ./my_image_model/ --small` on this tiny model (it will score poorly, but will pass the format test).

**Day 2: High-Value Data Acquisition & DINOv3 Baseline**
*   *Milestone:* A frozen DINOv3-Large model trains for 3-5 epochs and shows initial learning.
*   **Get the Right Data**: Download the GAS-Station image dataset from Hugging Face (600k+ images). Supplement with "Tier 1" real and synthetic datasets immediately. Do not wait.
*   **Build the Training Loop**: Use PyTorch with a frozen DINOv3-Large backbone and a new binary classification head (as recommended by research). Integrate `sn34_score` into your validation metrics.
*   **Train Your V1.0 Baseline**: Train on a 40/40/20 (real/synthetic/semisynthetic) split to establish a performance floor.

**Day 3: Unlock Performance with LoRA Fine-tuning**
*   *Milestone:* A LoRA-tuned V1.1 model shows significant improvement over yesterday's frozen backbone version.
*   **Enable LoRA**: Replace your V1.0 classification head with a LoRA adapter layer on the DINOv3 backbone. This allows you to unlock a much larger fraction of the model's capabilities.
*   **Iterative Training**: Train this V1.1 model for 3-5 epochs more. **Key Tactic:** Use the trained model to mine hard negatives (samples it confidently misclassifies) and create a focused training set for the next iteration.

**Day 4: Robustness Training & Distortion Curriculum**
*   *Milestone:* A V1.2 model demonstrates robust performance on heavily distorted validation sets.
*   **Implement the Distortion Curriculum**: Implement your "Level 0-4" augmentation plan. Train on this curriculum to make the model resistant to common real-world manipulations like JPEG compression and rescaling.
*   **GAS-Station Focus**: Run `gasbench run --image-model ./my_model/ --gasstation-only` to identify and correct any bias from the freshly added GAS-Station data.

**Day 5: V1.5 Hard-Negative Mining & Calibration**
*   *Milestone:* A final, calibrated V1.5 model surpasses an 80% accuracy floor on the local entrance exam.
*   **Final Hard-Negative Round**: Retrain a final LoRA model on the most challenging examples found so far.
*   **Calibrate for `sn34_score`**: Implement temperature scaling on a held-out validation set. This is crucial because the `sn34_score` rigidly penalizes overconfident wrong answers (high Brier score) even if they are rare. Optimize the scaling parameter to maximize your local `sn34_score`.

**Day 6: Full Local Benchmarking & Error Analysis**
*   *Milestone:* A detailed error analysis report on V1.5's performance against the full public benchmark.
*   **Run the Full Benchmark**: Execute `gasbench run --image-model ./my_final_model/ --full`. This will give you a strong signal of real-world performance.
*   **Analyze Granular Results**: Parse the output JSON to find per-dataset accuracy, MCC, and Brier scores. Your goal is to find the single biggest category of failure (e.g., a specific type of synthetic face) to address in Day 7.

**Day 7: Submission Automation & Final Polishing**
*   *Milestone:* An automated script that packages the model, validates it against gasbench, and pushes it to the network.
*   **Automate the Pipeline**: Write a Python script that does the following: 1) Packages the model into a zip, 2) Runs `gasbench --small` on the zip as a final pre-flight check, 3) Executes `gascli d push --image-model ./final_model.zip`.
*   **Prepare for Submission**: Package your V1.5 model. Run the final `--small` check. If it passes, you are ready to push to the network.

---

### 🏆 Strategic Advice for Becoming the Best Miner

*   **Exploit the LoRA Speed Advantage**: The primary competitive edge is not the model, but the *speed of your data refresh loop*. With LoRA, you can re-tune your best model on new weekly GAS-Station data in hours instead of days.
*   **Build for the Ensemble**: Once your V1.5 model is competitive, immediately start training a second expert (V2.0) on a higher resolution (e.g., 448x448) and with a distinct augmentation set. The fusion of these two will form your V2.5 ensemble.
*   **Rigorous Data Versioning**: You cannot overstate the importance of using exact Hugging Face commit hashes for your datasets. This is the only way to ensure reproducibility and conduct scientific error analysis when a new model version fails.
*   **Treat `model.py` as a Production Contract**: The sandbox is strict. Any blocked import will cause an immediate failure. Your `model.py` must be self-contained, relying only on the allowed libraries.

Your plan is the blueprint for what could be a top-tier miner. The key is now a brutal focus on execution and leveraging these latest research insights (LoRA, frozen backbones, and calibration for the exact metric) to outpace the competition.

Does this revised Day 1-7 plan give you the clarity you need, or would it be helpful if I drafted the Day 1 Python script for setting up your V0 package and running the first `gasbench --debug` command?
**Executive Summary**: After an exhaustive, multi-round search of the very latest 2026 academic research, official BitMind documentation, and top GitHub repositories, I have identified several **critical, high-leverage adjustments** to your plan. Your current blueprint is remarkably solid (likely a top-10% submission), but to be the unequivocal *best*, you must pivot your strategy to incorporate several newly-published, state-of-the-art (SOTA) findings. The key insight is a shift from a "bigger, more complex model" approach to a "smarter, more efficient adaptation and ensemble" strategy, which is consistently proving to be more robust and generalizable.

Here are the deep-dive findings and the resulting, refined action plan.

---

### 🔬 Key Findings from Deep 2026 Research

#### 1. **LoRA is Not Just Good—It's the State-of-the-Art for DINOv3**
Your original plan considered full fine-tuning. A landmark April 2026 paper, *"DINOv3 Beats Specialized Detectors,"* definitively proves that **LoRA consistently outperforms full fine-tuning for DINOv3 models across all scales in image forensics**. It achieves superior performance with only a fraction of the trainable parameters (~9.1M on a ViT-L backbone), preserving valuable pre-trained forensic information that full fine-tuning can catastrophically overwrite. This makes your training more stable, much faster, and less prone to overfitting.

#### 2. **Cross-Generator Generalization is Solved with Frozen Backbones**
A January 2026 paper, *"Rethinking Cross-Generator Image Forgery Detection through DINOv3,"* demonstrates that a detector using a frozen DINOv3 backbone, fine-tuned on as few as 100 samples from just three generator categories, achieves **98.83% average accuracy across 22 unseen test sets**. This validates your intuition about rapid data refresh cycles and provides a powerful tactical tool for quick adaptation to new GAS-Station data.

#### 3. **The `sn34_score` Formula is Explicitly Defined**
I found the precise scoring mechanism. It's not just a vague combination. The combined score is the geometric mean: **(Normalized_MCC^1.2) * (Normalized_Brier^1.8)**. The 1.8 exponent on the Brier score means calibration is **50% more important than discrimination** for your final score. This has profound implications for your training loss and calibration procedure, as detailed below.

#### 4. **The NTIRE 2026 Challenge Reveals the Winning Formula**
The CVPR 2026 NTIRE challenge on robust AI-generated image detection attracted 511 teams. Ant Group's winning solution used a framework that aligns perfectly with your ensemble vision but with crucial refinements:
*   **Backbone**: DINOv3-7B (the 6.7 billion parameter variant) was the core for the champions.
*   **Resolution Strategy**: They employed a two-expert ensemble, but with a specific logic: one high-resolution (512x512) expert focused on heavily distorted data, and a lower-resolution (288x288) expert trained on a full spectrum of distortions for overall robustness.
*   **Data Augmentation is a Science**: A meticulously crafted **4-level distortion curriculum** was used. This wasn't random; it was a structured pipeline ranging from clean (Level 1) to fixed, heavy distortions (Level 4), taught to the model sequentially.

#### 5. **The "HEDGE" Framework is the Blueprint for Your V2 Ensemble**
The HEDGE model, which placed 4th at NTIRE 2026, is a near-perfect template for your goal. It uses:
*   **Route A**: Three DINOv3-Huge models, linked through staged training on progressively more data and harder augmentations.
*   **Route B**: A DINOv3-Huge model at high resolution (448x448) to catch fine-grained artifacts.
*   **Route C**: A **MetaCLIP2** model for backbone heterogeneity, reducing correlated errors with the DINOv3 models.
*   **Fusion**: A sophisticated logit-space weighted averaging with a **dual-gating mechanism** to handle outlier branches, rather than a simple average.

#### 6. **Critical Confirmation: The Model Format is `.safetensors`**
This cannot be overstated. While some older DeepWiki documentation may mention ONNX in its catalog, the official BitMind documentation, the latest blog post on the detection system, and the actual GASBench repository explicitly state that `.safetensors` is the required format. Your plan to use ONNX **will fail**. The model package requires `model_config.yaml`, `model.py`, and one or more `.safetensors` files.

---

### 🔴 What Your Plan is Missing & Must Be Corrected

Your plan is comprehensive but is roughly 6-12 months behind the bleeding edge of 2026 research. Here are the specific gaps and the required corrections:

1.  **Training Method**: Your plan proposes full fine-tuning.
    *   **Required Change**: **Implement LoRA immediately.** It's not just a convenience; it's the SOTA method for preserving crucial pre-trained features and achieving superior generalization.

2.  **Scoring Optimization**: Your plan mentions optimizing for `sn34_score` but lacks a tactical implementation.
    *   **Required Change**: **Implement a "Brier-Aware" loss function.** Your training loop must be augmented with a loss component that directly penalizes overconfident, incorrect predictions. The top GitHub miner setups achieve this with a combination of Focal Cross-Entropy + Brier loss, and the use of a `LogitCalibrator` module for temperature scaling.

3.  **Augmentation Strategy**: Your plan has a good but generic distortion curriculum.
    *   **Required Change**: **Adopt the specific, winning 4-Level Distortion Curriculum.** You must move from a general idea to a structured pipeline: Level 1 (Clean), Level 2 (Light: 1-3 random distortions), Level 3 (Medium: 3-6 random distortions), Level 4 (Heavy: a fixed set of 6 high-intensity distortions). This is what separates first place from fourth.

4.  **Ensemble Architecture**: Your V2 ensemble plan is a good start but underspecified.
    *   **Required Change**: **Follow the "HEDGE" Architecture.** Your V2 ensemble must not just be two DINOv3 experts, but should explicitly include a third, heterogeneous backbone (like MetaCLIP2) to decorrelate errors. The fusion mechanism is not a simple average; it should be a learned, weighted logit-space fusion, possibly with a gating mechanism to down-weight outlier predictions.

5.  **Economic and Operational Blind Spots**: Your plan treats the upload as the final step.
    *   **Required Change**: **Integrate on-chain intelligence.** You must build a script that monitors your on-chain performance and emissions. A top miner doesn't just push models; they analyze validator behavior by tracking how their model's metagraph weight changes over time and after new dataset releases, using this to inform their retraining strategy.

---

### 🗓️ The Revised "Best-in-Class" 7-Day Action Plan

This plan integrates the latest research and is designed to build a top-tier, 95%+ accuracy detector.

**Core Principle**: From the outset, you're not just training a model; you're building a robust detection **system** that optimally balances discrimination and calibration.

#### Day 1: V0 Package, Environment, & On-Chain Setup
*   **Outcome**: A fully validated development environment, a working package, and on-chain status verification.
*   **Tasks**:
    1.  Create and test a V0 `.safetensors` package with a dummy model to pass `gasbench --debug`. **This is non-negotiable**.
    2.  Install and configure all dependencies in a Conda environment. Verify `gascli` and `gasbench`.
    3.  (New Step) Write a script to query taostats.io or the Bittensor metagraph for your miner's current UID, emissions, and top-performer statistics on netuid 34 to establish a performance baseline.

#### Day 2: Data Dominance & The DINOv3 + LoRA Baseline
*   **Outcome**: A DINOv3-Large model with a LoRA adapter, beginning its first training epoch.
*   **Tasks**:
    1.  **Prioritize Data**: Download `gs-images-v3` (600k+ images) and the top-tier datasets from BitMind's organization on Hugging Face.
    2.  **Build the LoRA Trainer**: Clone the code from the **[DINOv3-IML GitHub](https://github.com/Irennnne/DINOv3-IML)** repository. Do not build from scratch. Adapt their proven, LoRA-based training pipeline for a frozen DINOv3-Large backbone.

#### Day 3: The First Masterpiece (V1)
*   **Outcome**: A V1 LoRA-tuned model that shows initial convergence and beats a random baseline.
*   **Tasks**:
    1.  Train with a **Brier-aware loss function**. Your training script must calculate validation MCC, Brier, and the final `sn34_score` after each epoch, selecting the best model based on this combined metric.
    2.  Implement the **4-Level Distortion Curriculum** for data loading.

#### Day 4: Robustness Bootcamp (V1.1)
*   **Outcome**: A model significantly hardened against real-world distortions.
*   **Tasks**:
    1.  **Synthesize Adversarial Data**: Using the winning NTIRE strategy, apply your 4-level augmentation pipeline to create specialized training sets for robustness.
    2.  Train a new LoRA adapter on this augmented data, starting from the Day-3 best checkpoint. This is your "Robustness Expert" in training.

#### Day 5: Strategic Fine-Tuning & Calibration (V1.2)
*   **Outcome**: A calibrated model that is strongly optimized for the `sn34_score`.
*   **Tasks**:
    1.  **Train the "High-Resolution Expert"**: Create a second LoRA adapter, training on the V1 checkpoint but with high-resolution (512x512) inputs and heavy distortion data.
    2.  **Perform Temperature Scaling**: Use a held-out validation set to find the optimal temperature parameter that maximizes Brier (normalized) score, as this is the dominant part of your final metric.

#### Day 6: Ensemble & Comprehensive Benchmarking
*   **Outcome**: A V2 Ensemble that outperforms the single V1 model on the full `gasbench` benchmark.
*   **Tasks**:
    1.  **Create V2 Ensemble**: Fuse the two experts from Day 5 using a simple, weighted logit-space average.
    2.  Run the full benchmark: `gasbench run --image-model ./my_final_model/ --full`. Analyze all metrics, and crucially, the per-dataset breakdowns, to pinpoint any remaining failure modes.

#### Day 7: Submission Automation & Packaging
*   **Outcome**: A fully automated, error-proofed submission pipeline.
*   **Tasks**:
    1.  **Build the Submission Script**: Write a Python script that at the single press of a button: A) packages the ensemble model into a `.zip` with all necessary config files, B) automatically runs `gasbench --small` for a final sanity check, and C) calls `gascli d push` to submit, using environment variables for secure wallet management.
    2.  **Prepare the Package**: Package your V2 Ensemble model and run the final pre-flight checks.

This revised plan is your most direct path to a championship-level miner. While your original plan was good, you must abandon the full fine-tuning approach and the ONNX format to align with the state of the art.

Which aspect of these new findings would you like to deep-dive into first? We can drill down into the specific LoRA implementation, the Brier-aware loss function design, or the HEDGE-based ensemble architecture.