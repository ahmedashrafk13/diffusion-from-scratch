"""Samplers: ancestral DDPM, DDIM (Song et al., 2021), and classifier-free guidance (Ho & Salimans, 2022).

Both samplers take a `denoiser(x_t, t) -> eps` callable so guidance / inpainting conditioning
is composed outside the sampler loops.
"""
from __future__ import annotations

from typing import Callable

import torch

from .diffusion import GaussianDiffusion, _gather

Denoiser = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def make_denoiser(model, y: torch.Tensor | None = None, guidance: float = 0.0,
                  cond: torch.Tensor | None = None, null_label: int | None = None) -> Denoiser:
    """eps_hat = eps_uncond + w * (eps_cond - eps_uncond).

    guidance = w. w=1 is the plain conditional model, w=0 is unconditional, w>1 trades
    diversity for fidelity. Computed in one batched forward pass (cond and uncond stacked).
    `cond` (optional, same batch size as x) is concatenated on the channel axis.
    """
    def run(x, t, labels, c):
        return model(x if c is None else torch.cat([x, c], dim=1), t, labels).float()

    if y is None or guidance == 1.0:
        return lambda x, t: run(x, t, y, cond)
    null = torch.full_like(y, model.cfg.num_classes if null_label is None else null_label)
    if guidance == 0.0:
        return lambda x, t: run(x, t, null, cond)

    cond2 = None if cond is None else torch.cat([cond, cond])

    def guided(x, t):
        e_c, e_u = run(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]), cond2).chunk(2)
        return e_u + guidance * (e_c - e_u)

    return guided


@torch.no_grad()
def ddpm_sample(diff: GaussianDiffusion, denoiser: Denoiser, shape, device, generator=None,
                clip_x0: bool = True, x_T: torch.Tensor | None = None,
                known: tuple[torch.Tensor, torch.Tensor] | None = None, progress: bool = False) -> torch.Tensor:
    """Ancestral sampling, x_{t-1} = mu_tilde(x_t, x0_hat) + sqrt(beta_tilde_t) z, for t = T-1 .. 0.

    known = (x_known, keep_mask): pixels where keep_mask==1 are replaced by the forward-noised
    known image at every step (RePaint-style), so the background is preserved exactly.
    """
    x = torch.randn(shape, device=device, generator=generator) if x_T is None else x_T.to(device)
    steps = range(diff.T - 1, -1, -1)
    if progress:
        from tqdm import tqdm
        steps = tqdm(steps, desc="DDPM", leave=False)
    for i in steps:
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = denoiser(x, t)
        x0 = diff.predict_x0(x, t, eps)
        if clip_x0:
            x0 = x0.clamp(-1, 1)
        mean, log_var = diff.q_posterior(x0, x, t)
        if i > 0:
            noise = torch.randn(shape, device=device, generator=generator)
            x = mean + (0.5 * log_var).exp() * noise
        else:
            x = mean
        if known is not None and i > 0:
            xk, keep = known
            tk = torch.full_like(t, i - 1)
            xk_t = diff.q_sample(xk, tk, torch.randn(shape, device=device, generator=generator))
            x = keep * xk_t + (1 - keep) * x
    if known is not None:
        x = known[1] * known[0] + (1 - known[1]) * x
    return x


def ddim_timesteps(T: int, steps: int) -> list[int]:
    # evenly spaced ("uniform") sub-sequence, always ending at t=0
    seq = torch.linspace(0, T - 1, steps).round().long().unique().tolist()
    return seq


@torch.no_grad()
def ddim_sample(diff: GaussianDiffusion, denoiser: Denoiser, shape, device, steps: int = 50, eta: float = 0.0,
                generator=None, clip_x0: bool = True, x_T: torch.Tensor | None = None,
                known: tuple[torch.Tensor, torch.Tensor] | None = None, progress: bool = False) -> torch.Tensor:
    """DDIM update on a sub-sequence tau of time steps:

    x_{prev} = sqrt(abar_prev) x0_hat + sqrt(1 - abar_prev - sigma^2) eps_hat + sigma z
    sigma    = eta * sqrt((1-abar_prev)/(1-abar)) * sqrt(1 - abar/abar_prev)

    eta=0 is deterministic (an ODE map from x_T to x_0, which is what makes latent interpolation work);
    eta=1 recovers DDPM-like stochasticity on the sub-sequence.
    """
    x = torch.randn(shape, device=device, generator=generator) if x_T is None else x_T.to(device)
    seq = ddim_timesteps(diff.T, steps)
    pairs = list(zip(reversed(seq), [*reversed(seq[:-1]), -1]))
    if progress:
        from tqdm import tqdm
        pairs = tqdm(pairs, desc="DDIM", leave=False)
    abar = diff.alphas_cumprod
    for i, j in pairs:
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = denoiser(x, t)
        x0 = diff.predict_x0(x, t, eps)
        if clip_x0:
            x0 = x0.clamp(-1, 1)
            eps = diff.predict_eps(x, t, x0)
        a_t = _gather(abar, t, x.ndim)
        a_prev = _gather(abar, torch.full_like(t, j), x.ndim) if j >= 0 else torch.ones_like(a_t)
        sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).clamp_min(0).sqrt()
        x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp_min(0).sqrt() * eps
        if j >= 0 and eta > 0:
            x = x + sigma * torch.randn(shape, device=device, generator=generator)
        if known is not None and j >= 0:
            xk, keep = known
            xk_t = diff.q_sample(xk, torch.full_like(t, j), torch.randn(shape, device=device, generator=generator))
            x = keep * xk_t + (1 - keep) * x
    if known is not None:
        x = known[1] * known[0] + (1 - known[1]) * x
    return x


def slerp(a: torch.Tensor, b: torch.Tensor, w: float) -> torch.Tensor:
    """Spherical interpolation between Gaussian noise tensors (keeps the norm on the Gaussian shell)."""
    af, bf = a.flatten(), b.flatten()
    omega = torch.arccos((af @ bf / (af.norm() * bf.norm())).clamp(-1, 1))
    so = torch.sin(omega)
    if so.abs() < 1e-6:
        return (1 - w) * a + w * b
    return (torch.sin((1 - w) * omega) / so) * a + (torch.sin(w * omega) / so) * b
