import torch

from sn34disc.training.losses import brier_loss, focal_loss, loss_with_components, symmetric_kl_from_logits


def test_forensic_loss_is_focal_ce_plus_brier_and_has_finite_gradients() -> None:
    logits = torch.tensor([[2.0, -1.0], [-0.5, 1.5], [0.2, 0.1], [1.0, 1.2]], requires_grad=True)
    labels = torch.tensor([0, 1, 0, 1])

    loss, parts = loss_with_components(
        logits,
        labels,
        loss_name="forensic",
        brier_weight=0.25,
        focal_weight=1.0,
        focal_gamma=2.0,
        focal_alpha=0.5,
        label_smoothing=0.05,
    )
    expected = (
        torch.nn.functional.cross_entropy(logits.float(), labels.long(), label_smoothing=0.05)
        + focal_loss(logits, labels, gamma=2.0, alpha=0.5, label_smoothing=0.05)
        + 0.25 * brier_loss(logits, labels)
    )

    assert torch.allclose(loss, expected)
    assert parts["loss_name"] == "forensic"
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_ce_brier_loss_keeps_label_smoothing_off_for_baseline_parity() -> None:
    logits = torch.tensor([[1.0, -1.0], [-0.5, 0.5]], requires_grad=True)
    labels = torch.tensor([0, 1])

    loss, parts = loss_with_components(logits, labels, loss_name="ce_brier", brier_weight=0.25, label_smoothing=0.05)
    expected = torch.nn.functional.cross_entropy(logits.float(), labels.long()) + 0.25 * brier_loss(logits, labels)

    assert torch.allclose(loss, expected)
    assert parts["label_smoothing"] == 0.0


def test_symmetric_kl_from_logits_is_zero_for_matching_logits_and_finite() -> None:
    logits_a = torch.tensor([[2.0, -1.0], [-0.5, 1.5]], requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)

    same = symmetric_kl_from_logits(logits_a, logits_b)
    assert torch.allclose(same, torch.tensor(0.0), atol=1e-6)

    shifted = symmetric_kl_from_logits(logits_a, torch.flip(logits_b, dims=[1]))
    assert shifted.item() > 0.0
    shifted.backward()
    assert logits_a.grad is not None
    assert torch.isfinite(logits_a.grad).all()
