"""Correctness checks for the from-scratch diffusion math. CPU-only, ~20 s."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from dfs.diffusion import GaussianDiffusion, cosine_betas, linear_betas
from dfs.samplers import ddim_sample, ddim_timesteps, ddpm_sample, make_denoiser, slerp
from dfs.unet import UNet, UNetConfig


def test_schedules():
    lb = linear_betas(1000)
    assert lb[0] == pytest.approx(1e-4) and lb[-1] == pytest.approx(0.02)
    cb = cosine_betas(1000)
    abar = torch.cumprod(1 - cb, 0)
    assert abar[0] > 0.999 and abar[-1] < 1e-4
    assert (cb > 0).all() and (cb <= 0.999).all()
    # cosine destroys information more slowly in the middle than linear (its design goal)
    assert abar[500] > torch.cumprod(1 - lb, 0)[500]


def test_q_sample_marginals():
    d = GaussianDiffusion("linear")
    x0 = torch.full((20000, 1), 0.7)
    t = torch.full((20000,), 300)
    xt = d.q_sample(x0, t, torch.randn_like(x0))
    abar = d.alphas_cumprod[300].item()
    assert xt.mean().item() == pytest.approx(abar ** 0.5 * 0.7, abs=0.02)
    assert xt.var().item() == pytest.approx(1 - abar, abs=0.02)


def test_x0_eps_roundtrip():
    d = GaussianDiffusion("cosine")
    x0, eps = torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8)
    t = torch.tensor([0, 10, 500, 900])  # at t=999 1/sqrt(abar) ~ 1e3 amplifies fp32 rounding; ill-posed, not wrong
    xt = d.q_sample(x0, t, eps)
    assert torch.allclose(d.predict_x0(xt, t, eps), x0, atol=1e-3)
    assert torch.allclose(d.predict_eps(xt, t, x0), eps, atol=1e-3)


def test_posterior_matches_bayes():
    """Posterior mean/var from the coefficient formulas equals the product-of-Gaussians derivation."""
    d = GaussianDiffusion("linear")
    t = 400
    a, ab, abp = 1 - d.betas[t], d.alphas_cumprod[t], d.alphas_cumprod_prev[t]
    x0, xt = torch.tensor([0.3]), torch.tensor([-0.4])
    # q(x_{t-1}|x0) = N(sqrt(abp) x0, 1-abp);  q(x_t|x_{t-1}) = N(sqrt(a) x_{t-1}, 1-a)
    prec = 1 / (1 - abp) + a / (1 - a)
    mean = (abp.sqrt() * x0 / (1 - abp) + a.sqrt() * xt / (1 - a)) / prec
    m, logv = d.q_posterior(x0, xt, torch.tensor([t]))
    assert m.item() == pytest.approx(mean.item(), rel=1e-5)
    assert logv.exp().item() == pytest.approx((1 / prec).item(), rel=1e-5)


def _oracle(d, target):
    # exact eps for a dataset with a single point: eps = (x_t - sqrt(abar) x0) / sqrt(1 - abar)
    return lambda x, t: d.predict_eps(x, t, target.expand_as(x))


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
def test_samplers_recover_point_mass(schedule):
    d = GaussianDiffusion(schedule)
    target = torch.tensor([0.5, -0.25, 0.9]).reshape(1, 3, 1, 1)
    g = torch.Generator().manual_seed(0)
    x = ddim_sample(d, _oracle(d, target), (8, 3, 1, 1), "cpu", steps=20, generator=g)
    assert torch.allclose(x, target.expand_as(x), atol=1e-4)
    x = ddpm_sample(d, _oracle(d, target), (8, 3, 1, 1), "cpu", generator=g)
    assert torch.allclose(x, target.expand_as(x), atol=1e-3)


def test_ddim_deterministic_and_timesteps():
    d = GaussianDiffusion("cosine")
    seq = ddim_timesteps(1000, 50)
    assert seq[0] == 0 and seq[-1] == 999 and len(seq) == 50
    m = UNet(UNetConfig(image_size=8, base_channels=16, channel_mult=(1, 2), attn_resolutions=(4,), num_classes=3)).eval()
    xT = torch.randn(2, 3, 8, 8)
    den = make_denoiser(m, torch.tensor([0, 1]), guidance=2.0)
    a = ddim_sample(d, den, xT.shape, "cpu", steps=5, x_T=xT)
    b = ddim_sample(d, den, xT.shape, "cpu", steps=5, x_T=xT)
    assert torch.equal(a, b)


def test_unet_shapes_and_conditioning():
    cfg = UNetConfig(image_size=16, in_channels=7, base_channels=16, channel_mult=(1, 2, 2), attn_resolutions=(8,), num_classes=5)
    m = UNet(cfg).eval()
    x = torch.randn(3, 7, 16, 16)
    t = torch.tensor([1, 500, 999])
    out = m(x, t, torch.tensor([0, 4, 5]))  # 5 = null token
    assert out.shape == (3, 3, 16, 16)
    # zero-initialised output conv: a fresh net predicts exactly zero noise
    assert out.abs().max() == 0


def test_cfg_identities():
    torch.manual_seed(0)
    cfg = UNetConfig(image_size=8, base_channels=16, channel_mult=(1, 2), attn_resolutions=(4,), num_classes=3)
    m = UNet(cfg).eval()
    for p in m.parameters():  # break the zero-init so outputs depend on the label
        p.data.add_(torch.randn_like(p) * 0.05)
    x, t, y = torch.randn(2, 3, 8, 8), torch.tensor([10, 600]), torch.tensor([0, 2])
    cond = m(x, t, y)
    unc = m(x, t, torch.tensor([3, 3]))
    assert not torch.allclose(cond, unc)
    assert torch.allclose(make_denoiser(m, y, 1.0)(x, t), cond, atol=1e-5)
    assert torch.allclose(make_denoiser(m, y, 0.0)(x, t), unc, atol=1e-5)
    assert torch.allclose(make_denoiser(m, y, 3.0)(x, t), unc + 3 * (cond - unc), atol=1e-4)


def test_slerp_endpoints():
    a, b = torch.randn(3, 4, 4), torch.randn(3, 4, 4)
    assert torch.allclose(slerp(a, b, 0.0), a, atol=1e-5)
    assert torch.allclose(slerp(a, b, 1.0), b, atol=1e-5)


def test_fid_and_kid_math():
    import numpy as np
    from dfs.metrics import frechet_distance, kernel_inception_distance
    rng = np.random.default_rng(0)
    a = rng.normal(size=(800, 16))
    # identical distributions -> ~0; a pure mean shift of d in every dim -> 16 d^2 (covariances equal)
    assert abs(frechet_distance(a, a)) < 1e-6
    assert frechet_distance(a, a + 0.5) == pytest.approx(16 * 0.25, rel=1e-6)
    b = rng.normal(size=(800, 16))
    kid_same, _ = kernel_inception_distance(a, b, subsets=20, subset_size=400)
    kid_diff, _ = kernel_inception_distance(a, b + 1.0, subsets=20, subset_size=400)
    assert abs(kid_same) < 0.05 < kid_diff
