  ## 1. Connect To Rental Box

  ssh user@rental-ip

  Start a persistent terminal session:

  tmux new -s sn34

  If connection drops, reconnect:

  tmux attach -t sn34

  This is important. Do not run a 4-hour job in a naked SSH session.

  ———

  ## 2. Put Repo On Rental Box

  If repo already exists:

  cd ~/Bit_miner/sn34_discriminator
  git status

  If not:

  git clone https://github.com/Si-36/Bit_miner.git ~/Bit_miner
  cd ~/Bit_miner/sn34_discriminator

  If you are copying from local machine, use rsync from your local terminal:

  rsync -av --progress /home/sina/projects/BitMind_discriminator/sn34_discriminator/ user@rental-ip:~/Bit_miner/sn34_discriminator/

  Also copy needed local data/cache if not already on the box. The key file must exist:

  ls -lh artifacts/manifests/block_b29_balanced_splits.parquet

  If that file is missing, stop. Do not run F.2.

  Also verify the manifest image paths resolve on the rental box. A parquet
  copied without the actual image files is useless:

  python - <<'PY'
  import pandas as pd
  from pathlib import Path
  p="artifacts/manifests/block_b29_balanced_splits.parquet"
  df=pd.read_parquet(p)
  sample=df["local_path"].dropna().astype(str).head(200).tolist()
  missing=[x for x in sample if not Path(x).exists()]
  print("checked", len(sample), "sample paths")
  print("missing", len(missing))
  if missing:
      print("first missing:", missing[:5])
      raise SystemExit("manifest local_path files are missing on this rental box")
  PY

  If paths are missing, rsync the data directory or rebuild the manifest on the
  rental box with rental-local paths. Do not start F.2 until this passes.

  ———

  ## 3. Hugging Face Auth And Cache

  BitMind does not require Hugging Face auth. BitMind scores the submitted
  package, not your training login.

  Hugging Face auth is only needed if the model or dataset download is gated
  or private. DINOv3 may be public for some accounts/regions and gated for
  others.

  The current 2026 Hugging Face CLI is `hf`, not the older
  `huggingface-cli`. Use `hf auth login`, `hf auth whoami`, and `hf download`.

  The safe 2026 way is:

  - Do not commit tokens to git.
  - Do not put tokens in docs.
  - Use `HF_TOKEN` as an environment variable on the rental box.
  - Use `hf auth login`, not old `huggingface-cli login`.
  - Do not add the token to git credentials unless you need HF git pushes.
  - Cache the model once, then export packages with offline/local files.

  Do not run `hf auth login` before setup. On a fresh rental box, `hf` will not
  exist yet. `rent_box_setup.sh` installs the Python environment first, then
  uses `hf auth login` if `HF_TOKEN` exists.

  For an ephemeral rental box, use a read token by exporting it before setup:

  export HF_TOKEN="hf_xxx_your_token_here"

  Important:

  - No leading space inside the token value.
  - Do not paste the token into repo files.
  - If you pasted a token into chat/logs, revoke it and create a new read token.

  If you do not want the token stored on the box at all, just keep it as an
  environment variable for the current shell and do not run manual login:

  export HF_TOKEN="hf_xxx_your_token_here"

  `HF_TOKEN` overrides any stored token in the Hugging Face cache.

  Use current cache variables:

  export HF_HOME="/data/sn34/hf_cache"
  export HF_HUB_CACHE="/data/sn34/hf_cache/hub"
  export HF_XET_CACHE="/data/sn34/hf_cache/xet"
  export HF_XET_HIGH_PERFORMANCE=1
  export HF_HUB_DISABLE_TELEMETRY=1

  Do not use old variables like `HUGGING_FACE_HUB_TOKEN`.
  Avoid `TRANSFORMERS_CACHE`; use `HF_HUB_CACHE`.

  After setup installs dependencies, test DINO access:

  python - <<'PY'
  import os
  from transformers import AutoConfig
  m="facebook/dinov3-vitl16-pretrain-lvd1689m"
  cfg=AutoConfig.from_pretrained(m, token=os.environ.get("HF_TOKEN") or True)
  print("hidden_size", cfg.hidden_size)
  print("num_register_tokens", cfg.to_dict().get("num_register_tokens"))
  PY

  If this fails with 401/403/gated-repo:

  - accept the model license/terms on Hugging Face in your browser.
  - create a read token.
  - rerun `hf auth login --token "$HF_TOKEN" --no-add-to-git-credential`.

  The submitted package must not need HF auth. The exporter copies config and
  merged weights into the package and package loading uses local files.

  Practical order:

  - If you have `HF_TOKEN`, export it before `rent_box_setup.sh`.
  - `rent_box_setup.sh` will configure `HF_HOME`, `HF_HUB_CACHE`, and login via
    `hf auth login` if `HF_TOKEN` is present.
  - If setup fails at DINO download with 401/403, run:

  export HF_TOKEN="hf_xxx_your_token_here"
  bash scripts/rent_box_setup.sh

  - After DINO is cached, export/package uses local files and should not need
    network or HF auth.

  ———

  ## 4. Run Setup

  From the rental box:

  cd ~/Bit_miner/sn34_discriminator
  bash scripts/rent_box_setup.sh

  After setup, every new shell should restore the rental environment with:

  cd ~/Bit_miner/sn34_discriminator
  source scripts/rental_env.sh

  This restores `PATH` for `uv`, activates `.venv`, and exports `DATA_DIR`,
  `GASBENCH_CACHE`, and Hugging Face cache variables. Do this before smoke,
  training, sweep, export, or data download commands.

  On an RTX A6000 with driver CUDA `12.8`, setup installs the modern stable
  PyTorch CUDA stack from the `cu128` wheel index:

  - `torch==2.10.0`
  - `torchvision==0.25.0`
  - index: `https://download.pytorch.org/whl/cu128`

  This is intentional. Do not use the old `cu124` index. The rental driver
  reports CUDA 12.8, and the PyTorch wheel carries the CUDA runtime. If you
  must override for a different rental image:

  TORCH_CUDA_TAG=cu126 bash scripts/rent_box_setup.sh

  If you intentionally want to test a newer PyTorch, override explicitly and
  run the full smoke/parity chain before paid training:

  TORCH_VERSION=2.11.0 TORCHVISION_VERSION=0.26.0 TORCH_CUDA_TAG=cu130 bash scripts/rent_box_setup.sh

  Do not start F.2 on a newer untested stack until `f2_smoke_chain.sh`, LoRA
  export, and package parity pass on that exact stack.

  If setup fails with `/data: Permission denied`, do not use sudo unless you
  deliberately want root-owned data directories. Prefer a user-writable data
  path:

  DATA_DIR="$HOME/sn34_data" bash scripts/rent_box_setup.sh

  The setup script now falls back to `$HOME/sn34_data` automatically when
  `/data/sn34` is not writable.

  ———

  ## 4.1 If Training Data Is Missing

  The B.2.9 manifest is only an index. It does not contain images. If smoke
  fails with missing `local_path` files, choose exactly one path:

  - Fast path: copy/sync the existing local `gasbench_cache` to the rental.
  - Clean rental path: clone/install GASBench, download data on rental, rebuild
    B.2.9 so paths are rental-local.

  For the clean rental path:

  cd ~/Bit_miner
  test -d gasbench || git clone https://github.com/BitMind-AI/gasbench.git
  cd ~/Bit_miner/sn34_discriminator
  source scripts/rental_env.sh
  test -d ~/Bit_miner/gasbench
  uv pip install -e ~/Bit_miner/gasbench
  python -c "import gasbench; print(gasbench.__file__)"

  If `git clone` fails or the repo URL changes, stop and fix that first. Do not
  run `uv pip install -e ~/Bit_miner/gasbench` unless the directory exists.

  Then download and rebuild:

  python -m gasbench.cli download \
    --modality image \
    --full \
    --cache-dir "$GASBENCH_CACHE" \
    --concurrent 3 \
    --seed 34 \
    --no-eviction

  DATA_DIR="$DATA_DIR" GASBENCH_CACHE="$GASBENCH_CACHE" bash scripts/build_b29_manifest.sh

  If the build writes `block_b29_candidate_splits.parquet`, inspect it first,
  then make the expected F.2 default name:

  python - <<'PY'
  import pandas as pd
  p="artifacts/manifests/block_b29_candidate_splits.parquet"
  df=pd.read_parquet(p)
  print(df.groupby(["split","label"]).size())
  print(df["local_path"].head().to_string())
  PY

  cp artifacts/manifests/block_b29_candidate_splits.parquet \
     artifacts/manifests/block_b29_balanced_splits.parquet

  Then verify GPU:

  nvidia-smi

  Verify PyTorch:

  source .venv/bin/activate
  python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0));
  print(torch.cuda.get_device_properties(0).total_memory/1e9)"

  Expected:

  - CUDA available: True
  - GPU name correct
  - VRAM visible

  If CUDA is false, stop and fix environment.

  ———

  ## 5. Confirm Hugging Face / DINO Cache

  The training uses:

  facebook/dinov3-vitl16-pretrain-lvd1689m

  Check whether it can load locally:

  python - <<'PY'
  from transformers import AutoConfig
  m="facebook/dinov3-vitl16-pretrain-lvd1689m"
  cfg=AutoConfig.from_pretrained(m)
  print(cfg.hidden_size)
  print(cfg.to_dict().get("num_register_tokens"))
  PY

  If it downloads, fine. If no internet on rental, preload/cache the model
  before running full training. `rent_box_setup.sh` pre-downloads DINOv3-L
  into `/data/sn34/hf_cache`; this step is just a direct sanity check.

  Optional explicit modern download command:

  hf download facebook/dinov3-vitl16-pretrain-lvd1689m \
    --include "config.json" "preprocessor_config.json" "model.safetensors"

  If this command fails with gated/permission errors, fix `HF_TOKEN` before
  training.

  ———

  ## 6. Confirm Manifest Is Correct

  Run:

  python - <<'PY'
  import pandas as pd
  p="artifacts/manifests/block_b29_balanced_splits.parquet"
  df=pd.read_parquet(p)
  print("rows", len(df))
  print("splits")
  print(df["split"].value_counts())
  print("labels")
  print(df["label"].value_counts())
  print("datasets top")
  print(df["dataset"].value_counts().head(20))
  if "gasstation_iso_week" in df.columns:
      print("gas weeks")
      print(df["gasstation_iso_week"].dropna().value_counts().head(20))
  PY

  You want:

  - Train/val/cal present.
  - Both labels present.
  - Not dominated by one dataset.
  - GAS weeks visible if present.

  If this looks wrong, stop.

  ———

  ## 7. Run The Smoke Chain

  This is mandatory.

  bash scripts/f2_smoke_chain.sh

  What it proves:

  - F.2 training starts.
  - LoRA checkpoint saves.
  - Sweep runs.
  - selected_candidate.json exists.
  - Export merges LoRA.
  - Package parity passes.
  - Package forward works.
  - Package does not import peft.

  If this fails, do not run full F.2.

  If smoke is too slow, use smaller settings:

  EPOCHS=1 BATCH_SIZE=1 NUM_WORKERS=0 SMOKE_RES=288 bash scripts/f2_smoke_chain.sh f2_smoke_tiny

  Still, the full chain must pass.

  ———

  ## 8. Run Optional VRAM Smoke

  If your script exists:

  bash scripts/rent_box_smoke.sh 288 16

  If A100/H100:

  bash scripts/rent_box_smoke.sh 384 16

  You want:

  - No OOM.
  - Finite loss.
  - Finite gradient.
  - VRAM stable.

  ———

  ## 9. Start Full F.2 Training

  Default hard-mode:

  bash scripts/train_image.sh

  This uses:

  - B.2.9 balanced manifest.
  - DINOv3-L.
  - RSLoRA r=32 alpha=64.
  - true MAC head.
  - LPT clean/distorted.
  - PPL-inspired patch training.
  - SCL.
  - AuxFFN.
  - pairwise AUC.
  - BEMA/SWA/EMA checkpoint race.
  - GAS-week-capped hard sampler.

  Expected output directory:

  runs/experiments/f2_dinov3l_rslora_r32/

  ———

  ## 10. If VRAM Fails

  If OOM happens, do not change model first. Reduce batch and use accumulation.

  A6000 safer fallback:

  bash scripts/train_image.sh f2_dinov3l_rslora_r32_bs16 --batch-size 16 --grad-accum-steps 2

  More conservative:

  bash scripts/train_image.sh f2_dinov3l_rslora_r32_bs8 --batch-size 8 --grad-accum-steps 4

  Keep effective batch roughly same.

  ———

  ## 11. Monitor Training

  Open another tmux pane:

  tmux split-window -h
  watch -n 5 nvidia-smi

  In another pane:

  tail -f runs/experiments/f2_dinov3l_rslora_r32/train.log

  If no train log exists, watch terminal output.

  Look for:

  - loss finite.
  - sn34 not collapsing.
  - cal_sn34 printed.
  - brier_cal reasonable.
  - grad_skipped near zero.
  - No repeated OOM.
  - No NaN/Inf.

  If you see NaN repeatedly, stop. Do not let it run for hours.

  ———

  ## 12. Expected Training Artifacts

  After training, check:

  ls -lh runs/experiments/f2_dinov3l_rslora_r32/

  You should see some or all:

  train_report.json
  best_lora.safetensors
  best_calibrated_lora.safetensors
  ema_lora.safetensors
  bema_lora.safetensors
  swa_lora.safetensors
  best_val_records.parquet
  best_calibrated_calibrator.json

  If only train_report.json exists and no checkpoint, training failed.

  ———

  ## 13. Read Training Report

  python - <<'PY'
  import json
  p="runs/experiments/f2_dinov3l_rslora_r32/train_report.json"
  d=json.load(open(p))
  print("status", d.get("status"))
  print("best_val_sn34", d.get("best_val_sn34"))
  print("best_cal_sn34", d.get("best_calibrated_sn34", d.get("best_cal_sn34")))
  print("manifest", d.get("manifest_path"))
  print("sampler", d.get("sampler_summary"))
  print("checkpoints:")
  for k in ["best_ckpt","best_calibrated_ckpt","ema_ckpt","bema_ckpt","swa_ckpt"]:
      print(k, d.get(k))
  PY

  If manifest is not B.2.9 balanced, stop and rerun with correct manifest.

  ———

  ## 14. Sweep All Candidates And Resolutions

  Run:

  bash scripts/sweep_resolutions.sh runs/experiments/f2_dinov3l_rslora_r32

  This should evaluate:

  - raw
  - calibrated
  - EMA
  - BEMA
  - SWA

  At:

  - 384
  - 448
  - 512

  It writes:

  resolution_sweep.json
  selected_candidate.json

  Open selected:

  cat runs/experiments/f2_dinov3l_rslora_r32/selected_candidate.json

  Or prettier:

  python - <<'PY'
  import json
  p="runs/experiments/f2_dinov3l_rslora_r32/selected_candidate.json"
  d=json.load(open(p))
  print("candidate:", d["candidate"])
  print("checkpoint:", d["checkpoint"])
  print("resolution:", d["resolution"])
  print("calibrator:", d["calibrator"])
  print("metrics:", d["metrics_holdout"])
  PY

  Acceptable signs:

  - SN34 above 0.8723.
  - Brier below 0.0296.
  - Ideally Brier <=0.025.
  - Runtime not crazy.
  - Temperature not extreme.
  - Alpha not absurd.

  Temperature rough sanity:

  Good: 0.5–2.0
  Suspicious: <0.3 or >3.0

  Alpha rough sanity:

  Good: small/moderate
  Suspicious: huge shift that fixes only one split

  Suspicious does not automatically fail, but it means inspect GASBench small before trusting.

  ———

  ## 15. Export Selected Package

  Do not export before sweep.

  bash scripts/export_lora_package.sh runs/experiments/f2_dinov3l_rslora_r32

  This must find:

  selected_candidate.json

  If missing, export should fail. That is correct.

  Expected output:

  runs/experiments/f2_dinov3l_rslora_r32/package/
  runs/experiments/f2_dinov3l_rslora_r32/export_report.json

  Check package files:

  ls -lh runs/experiments/f2_dinov3l_rslora_r32/package

  Required:

  model.py
  model_config.yaml
  config.json
  preprocessor_config.json
  backbone.safetensors
  trainable_params.safetensors

  ———

  ## 16. Inspect Export Report

  python - <<'PY'
  import json
  p="runs/experiments/f2_dinov3l_rslora_r32/export_report.json"
  d=json.load(open(p))
  print("status", d["status"])
  print("package size GB", d["package_size_bytes_unzipped"]/1e9)
  print("calibration", d["calibration"])
  print("parity", d["parity"])
  PY

  Required:

  - status = pass
  - parity status = pass
  - max abs diff <= tolerance
  - prediction agreement 1.0
  - real images used > 0

  If parity fails, do not benchmark.

  ———

  ## 17. Package Import Safety

  Run:

  python - <<'PY'
  import sys, importlib, torch
  pkg="runs/experiments/f2_dinov3l_rslora_r32/package"
  sys.path.insert(0,pkg)
  if "model" in sys.modules:
      del sys.modules["model"]
  m=importlib.import_module("model")
  model=m.load_model(f"{pkg}/trainable_params.safetensors")
  x=torch.randint(0,256,(1,3,model.image_size,model.image_size),dtype=torch.uint8)
  y=model(x)
  print(y.shape, y.dtype)
  print("peft imported?", "peft" in sys.modules)
  assert y.shape == (1,2)
  assert "peft" not in sys.modules
  PY

  Must pass.

  ———

  ## 18. Run Preflight

  bash scripts/preflight_image.sh runs/experiments/f2_dinov3l_rslora_r32/package

  If preflight fails, fix package. Do not run GASBench full.

  ———

  ## 19. Run GASBench Debug

  bash scripts/run_gasbench_image.sh runs/experiments/f2_dinov3l_rslora_r32/package --debug

  Debug must pass:

  - Loads package.
  - Runs forward.
  - Runtime sane.
  - No import violation.

  ———

  ## 20. Run GASBench Small

  bash scripts/run_gasbench_image.sh runs/experiments/f2_dinov3l_rslora_r32/package --small

  Compare to current champion:

  Current champion:
  SN34     0.8723
  Brier    0.0296
  Accuracy 96.2%
  MCC      0.924

  F.2 wins only if:

  - SN34 > 0.8723.
  - Brier <= 0.0296.
  - Ideally Brier <= 0.025.
  - No major domain collapse.
  - Runtime acceptable.

  If accuracy improves but Brier worsens badly, do not ship. SN34 punishes Brier hard.

  ———

  ## 21. Inspect GASBench Domains

  After small benchmark, find the benchmark report/records. Then inspect weak domains.

  Generic pattern:

  find runs artifacts -iname "*gasbench*" -o -iname "*records*.parquet" | tail -20

  If records parquet exists:

  python - <<'PY'
  import pandas as pd, glob
  paths=glob.glob("**/*records*.parquet", recursive=True)
  print(paths[-10:])
  p=paths[-1]
  df=pd.read_parquet(p)
  print("using", p)
  if "dataset_name" in df.columns:
      name_col="dataset_name"
  elif "dataset" in df.columns:
      name_col="dataset"
  else:
      name_col=None
  if name_col:
      g=df.groupby(name_col)["correct"].mean().sort_values().head(20)
      print(g)
  PY

  Watch especially:

  - FakeClue-doc
  - FakeClue-FFPP
  - receipts
  - Nano-Banana
  - fresh GAS weeks
  - semisynthetic/face-swap
  - real high-quality portraits

  ———

  ## 22. Decision After Small

  ### Case A: F.2 Beats Champion

  If:

  SN34 > 0.8723
  Brier <= 0.0296
  runtime ok

  Then run full:

  bash scripts/run_gasbench_image.sh runs/experiments/f2_dinov3l_rslora_r32/package --full

  ### Case B: SN34 Up, Brier Worse

  Do not ship immediately.

  Try:

  - recalibration check
  - lower alpha if over-shifted
  - select candidate with lower Brier from sweep
  - inspect calibration split leakage/overfit

  ### Case C: Brier Better, SN34 Flat

  Good sign, but inspect MCC/domain failures. The model may be more calibrated but less decisive.

  ### Case D: Both Worse

  Do not continue F.2 default. Run ablations:

  - no PPL
  - no SCL
  - lower distortion
  - 384 only
  - mil_topk comparison if MAC fails specific domains

  ———

  ## 23. Run GASBench Full Only If Small Passes

  Full benchmark is expensive/time-consuming.

  bash scripts/run_gasbench_image.sh runs/experiments/f2_dinov3l_rslora_r32/package --full

  Save:

  - benchmark ID
  - records
  - report JSON
  - package hash
  - selected candidate JSON
  - export report

  ———

  ## 24. Package ZIP

  If full passes and you want to prepare submit package:

  bash scripts/preflight_image.sh runs/experiments/f2_dinov3l_rslora_r32/package

  Then zip using the project’s package zipper if available. If not, from inside package dir:

  cd runs/experiments/f2_dinov3l_rslora_r32/package
  zip -r ../image_detector_f2_dinov3l_rslora_r32.zip .
  cd -

  Check size:

  ls -lh runs/experiments/f2_dinov3l_rslora_r32/image_detector_f2_dinov3l_rslora_r32.zip

  ———

  ## 25. What To Save Before Closing Rental

  Copy these back:

  runs/experiments/f2_dinov3l_rslora_r32/train_report.json
  runs/experiments/f2_dinov3l_rslora_r32/resolution_sweep.json
  runs/experiments/f2_dinov3l_rslora_r32/selected_candidate.json
  runs/experiments/f2_dinov3l_rslora_r32/export_report.json
  runs/experiments/f2_dinov3l_rslora_r32/package/model_config.yaml
  runs/experiments/f2_dinov3l_rslora_r32/package/model.py
  runs/experiments/f2_dinov3l_rslora_r32/*.safetensors
  artifacts/benchmarks/
  artifacts/reports/

  From local machine:

  rsync -av --progress user@rental-ip:~/Bit_miner/sn34_discriminator/runs/experiments/f2_dinov3l_rslora_r32 ./sn34_discriminator/runs/experiments/
  rsync -av --progress user@rental-ip:~/Bit_miner/sn34_discriminator/artifacts/benchmarks ./sn34_discriminator/artifacts/
  rsync -av --progress user@rental-ip:~/Bit_miner/sn34_discriminator/artifacts/reports ./sn34_discriminator/artifacts/

  ———

  ## 26. What Not To Do

  Do not:

  - switch environment tools mid-run if the current venv works.
  - use old `huggingface-cli login`; use `hf auth login`.
  - commit or paste HF tokens into repo files.
  - train on block_b2_candidate_image_splits_size_safe.parquet.
  - export without selected_candidate.json.
  - ship identity calibration.
  - ship if package imports peft.
  - trust local val only.
  - trust sweep only.
  - skip GASBench small.
  - run full before debug/small passes.
  - assume 512 is better; let sweep decide.
  - assume BEMA is better; let sweep decide.
  - assume PPL is better; let GASBench decide.

  ———

  ## About uv

  Use uv only if your setup script already supports it or if you want reproducible installs.

  Good use:

  uv venv .venv
  uv pip install -e .

  But if rent_box_setup.sh already creates .venv and installs working dependencies, do not rewrite the environment just to be “modern.”

  BitMind does not score your package manager. It scores the package output.

  The latest/pro approach is:

  - keep package simple and deterministic.
  - keep training env reproducible enough.
  - log versions.
  - save reports.
  - prove package parity.
  - prove GASBench.

  That is already what your workflow now does.

  ———

  ## Final Recommended Command Sequence

  Use this exact sequence:

  cd ~/Bit_miner/sn34_discriminator

  source scripts/rental_env.sh

  # Optional if /data is not writable on your rental:
  # export DATA_DIR="$HOME/sn34_data"

  bash scripts/rent_box_setup.sh

  source scripts/rental_env.sh

  python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

  ls -lh artifacts/manifests/block_b29_balanced_splits.parquet

  bash scripts/f2_smoke_chain.sh

  bash scripts/train_image.sh

  bash scripts/sweep_resolutions.sh runs/experiments/f2_dinov3l_rslora_r32

  bash scripts/export_lora_package.sh runs/experiments/f2_dinov3l_rslora_r32

  bash scripts/preflight_image.sh runs/experiments/f2_dinov3l_rslora_r32/package

  bash scripts/run_gasbench_image.sh runs/experiments/f2_dinov3l_rslora_r32/package --debug

  bash scripts/run_gasbench_image.sh runs/experiments/f2_dinov3l_rslora_r32/package --small

  Only if small wins:

  bash scripts/run_gasbench_image.sh runs/experiments/f2_dinov3l_rslora_r32/package --full

  This is the clean, rental-safe, 2026-style path.
