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