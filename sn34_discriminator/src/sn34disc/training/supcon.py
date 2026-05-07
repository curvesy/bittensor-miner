"""Supervised Contrastive Loss (Khosla et al. 2020, NeurIPS).

Paper: "Supervised Contrastive Learning" (arXiv 2004.11362).
Reference impl: github.com/HobbitLong/SupContrast.

Convention used here (2026 standard):
  - 2-layer MLP projection head with L2-normalized output (SimCLR / SupCon convention).
  - Temperature 0.07 (SimCLR default; paper analyzes 0.05–0.5, all reasonable).
  - "Two augmented views" of each image are concatenated along the batch axis.
    Our clean and distorted views from the LPT pairwise pipeline are exactly
    that — feed both into the projector, stack labels, and let SupCon pull
    same-label features together across views and across the batch.

Training-only — projector and loss never enter the submitted package.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConProjector(nn.Module):
    """SimCLR/SupCon-style 2-layer projection MLP with L2-normalized output."""

    def __init__(self, in_dim: int, hidden_dim: int | None = None, proj_dim: int = 128):
        super().__init__()
        h = int(hidden_dim or in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.GELU(),
            nn.Linear(h, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(x), p=2, dim=-1)


def supcon_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Supervised contrastive loss (Khosla 2020, eq. 2).

    L = sum_i  (-1 / |P(i)|) * sum_{p in P(i)}
        log[ exp(z_i . z_p / tau) / sum_{a in A(i)} exp(z_i . z_a / tau) ]

    where A(i) = all indices except i, P(i) = subset of A(i) with same label as i.

    Args:
        features: (N, D) L2-normalized embeddings.
        labels: (N,) class labels.
        temperature: scalar tau.
    """
    device = features.device
    N = features.size(0)
    if N < 2:
        return features.sum() * 0.0

    sim = features @ features.t() / float(temperature)
    # numerical stabilization (paper trick: subtract per-row max).
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    eye = torch.eye(N, dtype=torch.bool, device=device)
    same_label = labels.view(-1, 1) == labels.view(1, -1)
    mask_pos = same_label & ~eye             # positives: same label, not self
    mask_neg_or_pos = ~eye                   # all others (denominator support)

    exp_sim = torch.exp(sim) * mask_neg_or_pos.float()
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12))

    n_pos = mask_pos.float().sum(dim=1)
    valid = n_pos > 0
    if not valid.any():
        return features.sum() * 0.0

    mean_log_prob_pos = (mask_pos.float() * log_prob).sum(dim=1) / n_pos.clamp_min(1.0)
    return -mean_log_prob_pos[valid].mean()
