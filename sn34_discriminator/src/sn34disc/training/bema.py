"""BEMA: Bias-Corrected EMA (Algorithm 1, OpenReview Q24AhdDsCq, NeurIPS 2025).

"EMA Without the Lag: Bias-Corrected Iterate Averaging Schemes" (arXiv 2508.00180).

Standard EMA introduces lag because it averages over old iterates while training
moves forward. BEMA adds a correction term proportional to the *drift* from the
EMA-tracking start point:

    beta_t = (rho + gamma * t)^(-kappa)              # EMA learning rate (decreasing)
    mu_hat^EMA <- (1 - beta_t) * mu_hat^EMA + beta_t * theta_t
    alpha_t = (rho + gamma * t)^(-eta)               # bias-correction strength
    mu_hat^BEMA = mu_hat^EMA + alpha_t * (theta_t - theta_0)

Defaults from paper appendix: rho=10, gamma=1, eta=0.2, kappa=0.5.
Initial theta_0 = first-step parameters; mu_hat starts equal to theta_0.

Drop-in replacement for fixed-decay EMA. Both keep variance reduction; BEMA
removes the lag bias.
"""
from __future__ import annotations

import torch


class BEMATracker:
    """Maintains theta_0, EMA, and BEMA states for a stream of parameter snapshots.

    Each call to ``update(named_params)`` is one BEMA step. Pass the parameter
    iterator yielded by your model at the cadence you want (per epoch is the
    common choice for end-of-training stabilization, per step also works).

    State dicts are stored on CPU to save GPU memory; they're cheap on the
    LoRA-only parameter set (we only track ``param.requires_grad`` tensors).
    """

    def __init__(self, rho: float = 10.0, gamma: float = 1.0, eta: float = 0.2, kappa: float = 0.5):
        self.rho = float(rho)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.kappa = float(kappa)
        self.theta_zero: dict[str, torch.Tensor] = {}
        self.ema: dict[str, torch.Tensor] = {}
        self.bema: dict[str, torch.Tensor] = {}
        self.t = 0

    def _snapshot(self, named_params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.detach().to("cpu", copy=True).contiguous() for k, v in named_params.items()}

    def update(self, named_params: dict[str, torch.Tensor]) -> None:
        if not self.theta_zero:
            self.theta_zero = self._snapshot(named_params)
            self.ema = {k: v.clone() for k, v in self.theta_zero.items()}
            self.bema = {k: v.clone() for k, v in self.theta_zero.items()}
            self.t = 1
        else:
            self.t += 1

        denom = self.rho + self.gamma * float(self.t)
        beta_t = denom ** (-self.kappa)
        alpha_t = denom ** (-self.eta)

        for key, value in named_params.items():
            theta_t = value.detach().to("cpu").contiguous()
            ref0 = self.theta_zero.get(key)
            if ref0 is None:
                # New param appeared mid-stream — initialize lazily.
                self.theta_zero[key] = theta_t.clone()
                self.ema[key] = theta_t.clone()
                self.bema[key] = theta_t.clone()
                continue
            ema_prev = self.ema[key]
            ema_new = (1.0 - beta_t) * ema_prev + beta_t * theta_t
            self.ema[key] = ema_new
            self.bema[key] = ema_new + alpha_t * (theta_t - ref0)

    def state_dict(self) -> dict[str, object]:
        return {
            "rho": self.rho,
            "gamma": self.gamma,
            "eta": self.eta,
            "kappa": self.kappa,
            "theta_zero": self.theta_zero,
            "ema": self.ema,
            "bema": self.bema,
            "t": self.t,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.rho = float(state.get("rho", self.rho))
        self.gamma = float(state.get("gamma", self.gamma))
        self.eta = float(state.get("eta", self.eta))
        self.kappa = float(state.get("kappa", self.kappa))
        self.theta_zero = dict(state.get("theta_zero", {}))  # type: ignore[arg-type]
        self.ema = dict(state.get("ema", {}))  # type: ignore[arg-type]
        self.bema = dict(state.get("bema", {}))  # type: ignore[arg-type]
        self.t = int(state.get("t", 0))


class SWATracker:
    """Equal-weighted (uniform) parameter average — Stochastic Weight Averaging."""

    def __init__(self) -> None:
        self.state: dict[str, torch.Tensor] = {}
        self.n = 0

    def update(self, named_params: dict[str, torch.Tensor]) -> None:
        self.n += 1
        w_new = 1.0 / float(self.n)
        for key, value in named_params.items():
            theta_t = value.detach().to("cpu").contiguous()
            if key not in self.state:
                self.state[key] = theta_t.clone()
            else:
                self.state[key] = (1.0 - w_new) * self.state[key] + w_new * theta_t

    def state_dict(self) -> dict[str, object]:
        return {"state": self.state, "n": self.n}

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.state = dict(state.get("state", {}))  # type: ignore[arg-type]
        self.n = int(state.get("n", 0))
