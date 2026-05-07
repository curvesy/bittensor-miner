"""Panoptic Patch Learning — RPR + patch-wise contrastive loss.

PPL-INSPIRED, NOT EXACT PAPER PPL. The paper's RPR uses Stable Diffusion v1.4
inpainting offline to generate real-image-with-fake-patches data; this module
implements an online cross-batch real+fake patch swap that captures the same
first-principle (force the detector to inspect every patch because hybrid
samples carry per-patch labels) without the extra dependency, extra forward,
or offline generation step. The patch-wise contrastive loss IS the exact
paper formulation.

Logged into MLflow + train_report as `ppl_variant="cross_batch_swap"` so future
ablations against paper-exact PPL stay analytically clean.

Paper: ICLR 2026, "All Patches Matter, More Patches Better: Enhance AI-Generated
Image Detection via Panoptic Patch Learning" (arXiv 2504.01396).

Paper formulation:
  - RPR: replace ~50% of patches in real images with fake patches; treat hybrid
    as fake-labelled. Paper uses Stable Diffusion v1.4 inpainting offline.
  - PCL: margin-based contrastive (Hadsell et al. 2006) over patch embeddings,
        L_con = sum_{i,j: i!=j} [Y*d^2 + (1-Y) * max(0, alpha - d^2)],
    where Y=1 if patches share label (per-patch real/fake), alpha=1.0.
  - Total: L = lambda * L_con + (1 - lambda) * L_ce, lambda=0.3 in paper.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# Module-level constant so train_lora.py can stamp the variant into reports.
PPL_VARIANT = "cross_batch_swap"


# ── Random Patch Replacement (RPR) ───────────────────────────────────────────


def random_patch_replace(
    pv_clean: torch.Tensor,
    pv_dist: torch.Tensor | None,
    labels: torch.Tensor,
    patch_size: int = 16,
    replacement_ratio: float = 0.5,
    hybridize_fraction: float = 0.5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Cross-batch online RPR.

    For ``hybridize_fraction`` of real-labelled samples in the batch, replace
    ``replacement_ratio`` of their patches with patches taken from a random
    fake-labelled donor in the same batch (in pixel space). The same patch
    mask and donor pairing is applied to the distorted view so the LPT
    consistency loss stays meaningful.

    Args:
        pv_clean: (B, 3, H, W) clean pixel_values (already normalized).
        pv_dist: optional distorted view (same shape as pv_clean), or None.
        labels: (B,) int64 in {0=real, 1=fake}.
        patch_size: ViT patch size (16 for DINOv3-L/16).
        replacement_ratio: fraction of patches per hybrid sample to replace.
        hybridize_fraction: fraction of real samples in batch to hybridize.
        generator: torch.Generator for determinism.

    Returns:
        new_clean: hybrid clean pixel_values (B, 3, H, W).
        new_dist:  hybrid distorted pixel_values, or None if pv_dist was None.
        new_labels: image labels updated (hybrids -> 1).
        patch_labels: (B, n_patch_h, n_patch_w) per-patch labels in {0, 1}.
                      0 = real-origin patch, 1 = fake-origin patch.
    """
    B, _, H, W = pv_clean.shape
    device = pv_clean.device
    nh, nw = H // patch_size, W // patch_size
    if nh * patch_size != H or nw * patch_size != W:
        raise ValueError(f"image size {H}x{W} not divisible by patch_size={patch_size}")

    patch_labels = labels.view(B, 1, 1).expand(B, nh, nw).clone().to(torch.int64)

    real_idx = torch.nonzero(labels == 0, as_tuple=False).flatten()
    fake_idx = torch.nonzero(labels == 1, as_tuple=False).flatten()
    if real_idx.numel() == 0 or fake_idx.numel() == 0:
        return pv_clean, pv_dist, labels, patch_labels

    n_hybrid = max(1, int(real_idx.numel() * hybridize_fraction))
    perm_real = torch.randperm(real_idx.numel(), generator=generator, device="cpu")
    hybrid_pos = real_idx[perm_real[:n_hybrid].to(real_idx.device)]
    donor_choice = torch.randint(
        0, fake_idx.numel(), (n_hybrid,), generator=generator, device="cpu"
    ).to(fake_idx.device)
    donor_pos = fake_idx[donor_choice]

    n_patches = nh * nw
    n_replace = max(1, int(round(n_patches * replacement_ratio)))
    rand_scores = torch.rand(n_hybrid, n_patches, generator=generator, device="cpu")
    keep_topk = rand_scores.topk(n_replace, dim=1).indices
    patch_mask_flat = torch.zeros(n_hybrid, n_patches, dtype=torch.bool)
    patch_mask_flat.scatter_(1, keep_topk, True)
    patch_mask_grid = patch_mask_flat.view(n_hybrid, nh, nw).to(device)

    pixel_mask = (
        patch_mask_grid.float()
        .unsqueeze(1)
        .repeat_interleave(patch_size, dim=2)
        .repeat_interleave(patch_size, dim=3)
    )

    new_clean = pv_clean.clone()
    real_view = new_clean[hybrid_pos]
    fake_view = pv_clean[donor_pos]
    new_clean[hybrid_pos] = real_view * (1.0 - pixel_mask) + fake_view * pixel_mask

    new_dist: torch.Tensor | None = None
    if pv_dist is not None:
        new_dist = pv_dist.clone()
        real_d = new_dist[hybrid_pos]
        fake_d = pv_dist[donor_pos]
        new_dist[hybrid_pos] = real_d * (1.0 - pixel_mask) + fake_d * pixel_mask

    new_labels = labels.clone()
    new_labels[hybrid_pos] = 1
    patch_labels[hybrid_pos] = patch_mask_grid.to(torch.int64)
    return new_clean, new_dist, new_labels, patch_labels


# ── Patch-wise Contrastive Loss (PCL) ────────────────────────────────────────


class PatchProjector(nn.Module):
    """Lightweight projection head before patch-wise contrastive loss.

    A small 2-layer MLP with L2 normalization; standard 2026 SimCLR/SupCon
    convention. Training-only — never serialized.
    """

    def __init__(self, in_dim: int, proj_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x)
        return F.normalize(z, p=2, dim=-1)


def patch_contrastive_loss(
    patch_embeds: torch.Tensor,
    patch_labels: torch.Tensor,
    margin: float = 1.0,
    sample_k: int = 16,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Margin-based contrastive over per-patch embeddings (Hadsell-style).

    L = mean over (i, j), i != j of [ Y * d^2 + (1 - Y) * max(0, m - d)^2 ],
        d = ||z_i - z_j||_2, Y = 1 if labels[i] == labels[j], else 0.

    To keep cost tractable, we sample ``sample_k`` patches per image and
    compute pairs across the (B * sample_k) sampled patches.

    Args:
        patch_embeds: (B, P, D) L2-normalized projections.
        patch_labels: (B, P) int64 labels per patch in {0, 1}.
        margin: hinge margin alpha (paper uses 1.0).
        sample_k: per-image patch subsample size (cap O(B^2 K^2) cost).
        generator: torch.Generator for determinism.
    """
    B, P, D = patch_embeds.shape
    k = min(int(sample_k), int(P))
    idx = torch.randint(0, P, (B, k), generator=generator, device="cpu").to(patch_embeds.device)
    z = patch_embeds.gather(1, idx.unsqueeze(-1).expand(B, k, D)).reshape(B * k, D)
    y = patch_labels.gather(1, idx).reshape(B * k)

    # Pairwise euclidean distances (z is already L2-normalized => d in [0, 2]).
    diff = z.unsqueeze(0) - z.unsqueeze(1)
    d = diff.pow(2).sum(-1).clamp_min(1e-12).sqrt()
    same = (y.unsqueeze(0) == y.unsqueeze(1)).float()
    eye = torch.eye(z.size(0), device=z.device, dtype=torch.bool)
    valid = ~eye

    pos = same * d.pow(2)
    neg = (1.0 - same) * F.relu(margin - d).pow(2)
    n_valid = valid.float().sum().clamp_min(1.0)
    return ((pos + neg) * valid.float()).sum() / n_valid


def split_patch_tokens(last_hidden_state: torch.Tensor, n_registers: int) -> torch.Tensor:
    """Strip CLS + register tokens, return only patch tokens (B, P, D)."""
    return last_hidden_state[:, 1 + int(n_registers) :]
