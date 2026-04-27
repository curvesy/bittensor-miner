from __future__ import annotations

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
