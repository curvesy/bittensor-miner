from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def brier_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits.float(), dim=1)[:, 1]
    return torch.mean((probs - labels.float()) ** 2)


def ce_plus_brier_loss(logits: torch.Tensor, labels: torch.Tensor, brier_weight: float = 0.25) -> torch.Tensor:
    return F.cross_entropy(logits.float(), labels.long()) + float(brier_weight) * brier_loss(logits, labels)


def focal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float = 2.0,
    alpha: float | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    ce = F.cross_entropy(logits.float(), labels.long(), reduction="none", label_smoothing=float(label_smoothing))
    pt = torch.exp(-ce)
    loss = (1.0 - pt).pow(float(gamma)) * ce
    if alpha is not None:
        labels_f = labels.float()
        alpha_t = labels_f * float(alpha) + (1.0 - labels_f) * (1.0 - float(alpha))
        loss = alpha_t * loss
    return loss.mean()


def pairwise_auc_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Differentiable pairwise AUC ranking loss (LOGER 2026 / Calders & Jaroszewicz 2007).

    For each (positive, negative) pair, penalize cases where the positive score
    isn't strictly above the negative one. Uses the logistic / BCE-on-difference
    form ``softplus(s_neg - s_pos)`` — equivalent to ``-log sigmoid(s_pos - s_neg)``.
    This is the most numerically stable common 2026 choice and is what allRank
    uses as the default pairwise BCE loss.

    Score is the binary "fake-ness" margin: ``logits[:, 1] - logits[:, 0]``.
    Returns 0 if the batch contains only one class.

    Cost: O(|pos| * |neg|). At batch=32 balanced that's ~256 pair evaluations.
    """
    if logits.dim() != 2 or logits.size(-1) < 2:
        raise ValueError("pairwise_auc_loss expects 2-d logits with >=2 classes")
    score = logits[:, 1].float() - logits[:, 0].float()
    pos = score[labels.long() == 1]
    neg = score[labels.long() == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.sum() * 0.0
    diff = neg.unsqueeze(0) - pos.unsqueeze(1)
    return F.softplus(diff).mean()


def symmetric_kl_from_logits(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Symmetric KL consistency between two logit tensors.

    Used for DCPT-style clean/degraded training. Inputs are logits for the same
    labels/images under two deterministic views.
    """
    log_probs_a = F.log_softmax(logits_a.float(), dim=1)
    log_probs_b = F.log_softmax(logits_b.float(), dim=1)
    probs_a = log_probs_a.exp()
    probs_b = log_probs_b.exp()
    kl_ab = F.kl_div(log_probs_a, probs_b.detach(), reduction="batchmean")
    kl_ba = F.kl_div(log_probs_b, probs_a.detach(), reduction="batchmean")
    return 0.5 * (kl_ab + kl_ba)


def forensic_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    brier_weight: float = 0.25,
    focal_weight: float = 0.0,
    focal_gamma: float = 2.0,
    focal_alpha: float | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    ce = F.cross_entropy(logits.float(), labels.long(), label_smoothing=float(label_smoothing))
    brier = brier_loss(logits, labels)
    total = ce + float(brier_weight) * brier
    if focal_weight > 0:
        total = total + float(focal_weight) * focal_loss(
            logits,
            labels,
            gamma=focal_gamma,
            alpha=focal_alpha,
            label_smoothing=label_smoothing,
        )
    return total


def loss_with_components(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_name: str = "ce_brier",
    brier_weight: float = 0.25,
    focal_weight: float = 1.0,
    focal_gamma: float = 2.0,
    focal_alpha: float | None = 0.5,
    label_smoothing: float = 0.05,
) -> tuple[torch.Tensor, dict[str, Any]]:
    ce = F.cross_entropy(logits.float(), labels.long(), label_smoothing=float(label_smoothing if loss_name == "forensic" else 0.0))
    brier = brier_loss(logits, labels)
    if loss_name == "ce_brier":
        loss = ce + float(brier_weight) * brier
        focal = None
    elif loss_name == "forensic":
        focal = focal_loss(
            logits,
            labels,
            gamma=focal_gamma,
            alpha=focal_alpha,
            label_smoothing=label_smoothing,
        )
        loss = ce + float(focal_weight) * focal + float(brier_weight) * brier
    else:
        raise ValueError(f"loss_name must be 'ce_brier' or 'forensic', got {loss_name!r}")
    return loss, {
        "loss_total": float(loss.detach().cpu()),
        "loss_ce": float(ce.detach().cpu()),
        "loss_brier": float(brier.detach().cpu()),
        "loss_focal": None if focal is None else float(focal.detach().cpu()),
        "loss_name": loss_name,
        "brier_weight": float(brier_weight),
        "focal_weight": float(focal_weight),
        "focal_gamma": float(focal_gamma),
        "focal_alpha": None if focal_alpha is None else float(focal_alpha),
        "label_smoothing": float(label_smoothing if loss_name == "forensic" else 0.0),
    }
