from __future__ import annotations

import numpy as np

from sn34disc.evaluation.metrics import brier_score, compute_binary_metrics, sn34_score


def assert_close(actual: float, expected: float, tol: float = 1e-9) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{actual} != {expected}")


def main() -> int:
    y = np.array([0, 1, 1, 0])
    perfect = np.array([[0.99, 0.01], [0.01, 0.99], [0.05, 0.95], [0.9, 0.1]])
    random = np.array([[0.5, 0.5]] * 4)
    wrong = 1.0 - perfect

    perfect_metrics = compute_binary_metrics(y, perfect)
    random_metrics = compute_binary_metrics(y, random)
    wrong_metrics = compute_binary_metrics(y, wrong)

    if perfect_metrics.mcc <= 0.99:
        raise AssertionError("perfect MCC should be high")
    assert_close(brier_score(y, random[:, 1]), 0.25)
    if random_metrics.sn34_score > 1e-5:
        raise AssertionError("random Brier should collapse SN34")
    if wrong_metrics.brier <= perfect_metrics.brier:
        raise AssertionError("overconfident wrong Brier should be worse")
    if sn34_score(perfect_metrics.mcc, 0.24) >= perfect_metrics.sn34_score:
        raise AssertionError("worse Brier should reduce SN34")

    media = np.array(["real", "synthetic", "semisynthetic", "real"])
    semi_metrics = compute_binary_metrics(y, perfect, media)
    if semi_metrics.semisynthetic_fnr != 0.0:
        raise AssertionError("semisynthetic FNR should be tracked separately")

    print("step6 metric tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
