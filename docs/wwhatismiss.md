Great question. The short answer: **DINOv3-L is the right choice right now, for four hard constraints specific to your project.** Larger models exist and do perform better — but they are blocked by real barriers, not arbitrary conservatism.

***

## The Four Hard Constraints Blocking Larger Models Today

### 1. Your GPU: RTX 3070 Laptop (8 GB VRAM)

DINOv3-L (300M params) at 384px resolution already barely fits at batch=4 with gradient checkpointing. Look at what larger models require:

| Model | Params | VRAM (384px, batch 4) | Your GPU | Rental needed? |
|---|---|---|---|---|
| **DINOv3-L** (current) | 300M | ~7–8 GB | ✅ barely fits | No |
| DINOv3-H+ | 840M | ~22–28 GB | ❌ OOM | Yes — A100 |
| DINOv3-7B | 6.7B | ~80+ GB | ❌ impossible | Yes — H100/B200 |

You literally cannot run DINOv3-H+ on your local machine. This is why the plan gates bigger backbones behind Block F (rented GPU), and Block F is gated behind Block E passing first. [huggingface](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)

### 2. GASBench Inference Timeout

The BitMind validator sends one image every ~30 seconds and has a strict per-batch inference timeout. A miner that returns the right answer too slowly scores **zero** on that challenge, same as a wrong answer.

DINOv3-H+ (840M params) at 384px takes roughly 3–4× longer per forward pass than DINOv3-L. DINOv3-7B is ~22× slower. Your E.4 gate requires `runtime margin ≥ 25%` — larger models may fail this gate even if accuracy is higher. Your plan correctly tests GASBench batched runtime before any block progresses.

### 3. NTIRE 2026 Evidence — L Beats H in Some Real Conditions

The NTIRE 2026 #2 team (LOGER, private AUC 0.8824) used DINOv3-H+ for their **global branch** but used **DINOv3-L for their local (patch/MIL) branch** — and the local branch is what closed face-swap FNR. The #1 team (ShallowReal, private AUC 0.9168) used **DINOv3-L + LoRA rank 32** and beat teams using DINOv3-H+ full fine-tune. [arxiv](https://arxiv.org/html/2604.24163v1)

This is the key insight: **LoRA-adapted DINOv3-L can outperform full-FT DINOv3-H+** because LoRA forces better regularization and DINOv3-L's features are already very strong. Bigger is not always better when you have limited data (~31K rows).

### 4. ZIP Size Limit ≤ 5 GB

Your plan records this gate explicitly. DINOv3-H+ weights alone are ~3.2 GB in bf16. Add backbone config, head, calibrator, and you are close to or over the 5 GB slot limit. DINOv3-7B is impossible to fit. DINOv3-L in bf16 is ~600 MB, leaving room for everything else.

***

## When You SHOULD Upgrade

The plan already has the right answer:

- **Block F** (rented A100 80GB): Try DINOv3-L **LoRA rank 32** first (NTIRE winner setting). Then try DINOv3-H+ LoRA **only if** DINOv3-L LoRA doesn't reach your SN34 target and budget allows.
- **DINOv3-7B**: Not practical for a single-miner BitMind slot. Too slow, too large, exceeds ZIP limit.

The correct upgrade path is **L frozen → L LoRA r32 → H+ LoRA** — not jumping straight to H+ or 7B.

***

## Bottom Line

DINOv3-L is not a compromise — it's the NTIRE 2026 **winning backbone** (ShallowReal used it). Your 0.817 SN34 came from a **1-epoch frozen probe with batch=4**. A properly trained DINOv3-L with LoRA r32, dynamic resolution, forensic loss, and hard-bucket sampling should realistically reach 0.87–0.92 — which is competitive at the top of SN34 leaderboard. You don't need a bigger model. You need better training on the model you already have. [arxiv](https://arxiv.org/html/2604.24163v1)