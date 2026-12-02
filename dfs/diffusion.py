"""Gaussian diffusion implemented from the DDPM equations (Ho et al., 2020).

Forward process     q(x_t | x_0) = N( sqrt(abar_t) x_0, (1 - abar_t) I )            (closed form)
Posterior           q(x_{t-1} | x_t, x_0) = N( mu_tilde, beta_tilde_t I )
                      mu_tilde   = [sqrt(abar_{t-1}) beta_t / (1-abar_t)] x_0 + [sqrt(alpha_t)(1-abar_{t-1}) / (1-abar_t)] x_t
                      beta_tilde = (1-abar_{t-1}) / (1-abar_t) * beta_t
Objective           L_simple = E_{t, x_0, eps} || eps - eps_theta(x_t, t) ||^2
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def linear_betas(T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    # Ho et al. use 1e-4..0.02 for T=1000; rescale so other T keep the same total noise
    scale = 1000 / T
    return torch.linspace(scale * beta_start, scale * beta_end, T, dtype=torch.float64)


def cosine_betas(T: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    """Nichol & Dhariwal (2021): abar(t) = cos^2(((t/T + s)/(1 + s)) * pi/2)."""
    f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    betas = [min(1 - f(i + 1) / f(i), max_beta) for i in range(T)]
    return torch.tensor(betas, dtype=torch.float64)


def make_betas(schedule: str, T: int) -> torch.Tensor:
    if schedule == "linear":
        return linear_betas(T)
    if schedule == "cosine":
        return cosine_betas(T)
    raise ValueError(f"unknown schedule {schedule!r}")


def _gather(a: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
    return a.to(t.device)[t].float().reshape(-1, *([1] * (ndim - 1)))


class GaussianDiffusion:
    def __init__(self, schedule: str = "cosine", T: int = 1000):
        self.schedule, self.T = schedule, T
        betas = make_betas(schedule, T)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])

        self.betas = betas
        self.alphas_cumprod = abar
        self.alphas_cumprod_prev = abar_prev
        self.sqrt_abar = abar.sqrt()
        self.sqrt_one_minus_abar = (1 - abar).sqrt()
        self.sqrt_recip_abar = (1 / abar).sqrt()
        self.sqrt_recipm1_abar = (1 / abar - 1).sqrt()
        self.posterior_var = betas * (1 - abar_prev) / (1 - abar)
        # beta_tilde_0 = 0; clip the log so the first step is finite
        self.posterior_log_var = torch.log(torch.cat([self.posterior_var[1:2], self.posterior_var[1:]]))
        self.posterior_coef_x0 = betas * abar_prev.sqrt() / (1 - abar)
        self.posterior_coef_xt = (1 - abar_prev) * alphas.sqrt() / (1 - abar)

    # ---- forward process ----
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        n = x0.ndim
        return _gather(self.sqrt_abar, t, n) * x0 + _gather(self.sqrt_one_minus_abar, t, n) * noise

    # ---- reverse-process helpers ----
    def predict_x0(self, xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        n = xt.ndim
        return _gather(self.sqrt_recip_abar, t, n) * xt - _gather(self.sqrt_recipm1_abar, t, n) * eps

    def predict_eps(self, xt: torch.Tensor, t: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        n = xt.ndim
        return (_gather(self.sqrt_recip_abar, t, n) * xt - x0) / _gather(self.sqrt_recipm1_abar, t, n)

    def q_posterior(self, x0: torch.Tensor, xt: torch.Tensor, t: torch.Tensor):
        n = xt.ndim
        mean = _gather(self.posterior_coef_x0, t, n) * x0 + _gather(self.posterior_coef_xt, t, n) * xt
        return mean, _gather(self.posterior_log_var, t, n)

    # ---- training objective ----
    def loss(self, model, x0: torch.Tensor, y: torch.Tensor | None = None, cond: torch.Tensor | None = None,
             weight: torch.Tensor | None = None) -> torch.Tensor:
        """Noise-prediction MSE. `cond` is concatenated to x_t on the channel axis (inpainting);
        `weight` is an optional per-pixel loss weight (e.g. up-weight the masked region)."""
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        inp = xt if cond is None else torch.cat([xt, cond], dim=1)
        eps = model(inp, t, y)
        err = (eps.float() - noise) ** 2
        if weight is not None:
            return (err * weight).sum() / (weight.sum() * err.shape[1] / weight.shape[1]).clamp_min(1.0)
        return err.mean()
