• Based on the docs, repo code, and BitMind/GAS material, this is the plan I would follow for you.

  Core Decision
  Build discriminative image mining first for SN34. Use the two-DINOv3 image detector idea, but submit it through the current GASBench binary
  interface.

  The important distinction:

  Good architecture: two DINOv3 experts inside one image detector package
  Current output format: [real, synthetic]
  Semisynthetic: train on it, but label/score it as synthetic

  The current GASBench code maps:

  real -> 0
  synthetic -> 1
  semisynthetic -> 1

  References: gasbench/src/gasbench/constants.py:1, gasbench/docs/Safetensors.md:44, gasbench/src/gasbench/benchmarks/utils/inference.py:85.

  Target Architecture
  Your first serious image model should be:

  ImageDetectorEnsemble
  ├── DINOv3 Expert A
  │   ├── normal resolution, e.g. 224/256/288
  │   ├── broad real-vs-synthetic training
  │   └── standard robust augmentation
  ├── DINOv3 Expert B
  │   ├── higher resolution, e.g. 384/448/512 if compute allows
  │   ├── harder distortion curriculum
  │   └── more semisynthetic/manipulation emphasis
  ├── logit fusion
  │   └── weighted average of logits
  └── temperature scaling
      └── calibrated final [real, synthetic] logits

  Do not average probabilities first. Fuse logits, then calibrate. This matters because sn34_score uses MCC and Brier, and Brier punishes bad
  confidence.

  If your GPU budget is limited, do this instead:

  Phase 1: one DINOv3-Large expert
  Phase 2: add second DINOv3 expert
  Phase 3: optional CLIP/MetaCLIP/C-RADIO branch

  Do not start with Qwen/Molmo as the submitted model. Use them later only for offline help: hard-negative mining, data inspection, pseudo-
  labeling, or video research.

  What You Need To Build
  Create one valid model package:

  image_detector_v1/
  ├── model_config.yaml
  ├── model.py
  └── model.safetensors

  model_config.yaml should be binary:

  name: "dinov3-image-detector-v1"
  version: "1.0.0"
  modality: "image"
  dtype: "bfloat16"

  preprocessing:
    resize: [288, 288]

  model:
    num_classes: 2
    weights_file: "model.safetensors"

  Your forward() must receive uint8 [B, 3, H, W] and normalize internally. GASBench handles resize/crop pipeline; your model handles
  normalization.

  Data Plan
  Use image only first. Do not download everything blindly.

  Training mix:

  40% real
  40% synthetic
  20% semisynthetic labeled as synthetic

  Priority data:

  Fresh adversarial:
  - gasstation/gs-images-v3

  Real:
  - nlphuji/flickr30k
  - drawthingsai/megalith-10m
  - bitmind/bm-eidon-image
  - bitmind/celeb-a-hq
  - bitmind/ffhq-256
  - bitmind/MS-COCO-unique-256
  - bitmind/open-image-v7-256

  Synthetic:
  - bitmind/Dalle-3-1M
  - bitmind/JourneyDB
  - bitmind/GenImage_MidJourney
  - bitmind/klingai-images
  - bitmind/ideogram-27k
  - bitmind/SyntheticFacesHQ

  Semisynthetic:
  - bitmind/face-swap
  - Rapidata/bananamark-style manipulation datasets if available

  Use the live config as the source of truth: gasbench/src/gasbench/dataset/configs/image_datasets.yaml:1.

  Training Recipe
  Train for robustness, not clean accuracy.

  Use augmentations:

  JPEG quality 30-95
  random resize/crop
  Gaussian blur
  Gaussian noise
  color jitter
  web compression artifacts
  downscale-upscale
  mild sharpening
  random crop probability

  Loss:

  Start: CrossEntropy or Focal Loss
  Better: Focal Loss + label smoothing
  Validation: monitor MCC, Brier, sn34_score separately
  Final: temperature scaling on validation split

  The validation split must include:

  real
  synthetic
  semisynthetic-as-synthetic
  fresh GAS-Station samples
  distorted samples

  Local Benchmark Flow
  Install first:

  cd /home/sina/projects/BitMind_discriminator/bitmind-subnet
  ./install.sh --no-system-deps
  source .venv/bin/activate
  gascli --help

  Install GASBench:

  cd /home/sina/projects/BitMind_discriminator/gasbench
  pip install -e .
  gasbench --help

  Test package validity:

  gasbench run --image-model /path/to/image_detector_v1 --debug

  Entrance exam simulation:

  gasbench run --image-model /path/to/image_detector_v1 --small

  Full public benchmark:

  gasbench run --image-model /path/to/image_detector_v1 --full

  Fresh GAS-only check:

  gasbench run --image-model /path/to/image_detector_v1 --gasstation-only

  Do not push until --small passes cleanly and --full is not embarrassing.

  Submission Flow
  Package:

  cd /path/to/image_detector_v1
  zip -r ../image_detector_v1.zip model_config.yaml model.py model.safetensors

  Push image only:

  cd /home/sina/projects/BitMind_discriminator/bitmind-subnet
  source .venv/bin/activate

  gascli d push \
    --image-model /path/to/image_detector_v1.zip \
    --wallet-name YOUR_WALLET \
    --wallet-hotkey YOUR_HOTKEY \
    --netuid 34

  Check performance:

  gascli d perf --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY
  gascli d perf --modality image --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY

  Mainnet is netuid 34. Your cloned code says testnet UID is 379: bitmind-subnet/gas/config.py:1. Older docs mentioning other testnet IDs should
  be treated as stale.

  30-Day Plan
  Week 1:

  Set up bitmind-subnet and gasbench.
  Create valid dummy image package.
  Make gasbench --debug run.
  Build one-DINOv3 image detector.
  Train on curated image data.

  Week 2:

  Run --small and --full repeatedly.
  Fix package bugs.
  Add robust augmentations.
  Add calibration.
  Push only if entrance-style result is strong.

  Week 3:

  Add second DINOv3 expert.
  Train Expert B differently: higher res, harder distortions, semisynthetic-heavy.
  Fuse logits.
  Temperature-scale final ensemble.
  Compare v1 vs v2 on same validation and gasbench runs.

  Week 4:

  Push best image model.
  Monitor gascli d perf.
  Start weekly refresh loop with newest GAS-Station data.
  Begin video model research only after image is stable.

  After Image Works
  Video second:

  DINOv3 frame encoder
  temporal pooling or small transformer
  binary [real, synthetic] output
  train on gs-videos-v3 + real video + semisynthetic video

  Audio last:

  Only start if image/video are stable or you have a strong audio deepfake model.

  Weekly Operating Loop
  Every week:

  Pull newest GAS-Station samples.
  Fine-tune.
  Run gasbench --small.
  Run gasbench --full or targeted datasets.
  Check Brier and MCC separately.
  Only push if the new model beats your previous checkpoint.
  Archive every package and result JSON.

  My Direct Recommendation
  Your best path is:

  1. Image only first.
  2. Build a valid Safetensors binary detector package.
  3. Train one DINOv3-Large detector.
  4. Pass gasbench --small.
  5. Add second DINOv3 expert.
  6. Fuse logits and calibrate.
  7. Push image to SN34.
  8. Retrain weekly on GAS-Station.
  9. Add video later.

  The two-DINOv3 idea from your docs is good. The stale part was the 3-class output and some old ONNX/testnet commands. Current plan: two DINOv3
  experts, binary Safetensors GASBench package, image-first mining.

