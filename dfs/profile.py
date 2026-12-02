"""Run profiles: one code path, three compute budgets. Selected with the DFS_PROFILE environment variable.

  local  - 4 GB GTX 1650 (fp32: its fp16 cuDNN path is slower and produced NaNs), small batches, FID-1k
  colab  - 16 GB T4 (fp16 autocast), bigger batches, more steps, FID-5k, SD at its native 512 px
  smoke  - every stage for a handful of steps with tiny networks, written to *_smoke directories so a
           smoke run can never touch real checkpoints, synthetic pools or results

Network *architectures* are identical in local and colab, so numbers from either are the same model family.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = os.environ.get("DFS_PROFILE", "local")
if NAME not in ("local", "colab", "smoke"):
    raise ValueError(f"DFS_PROFILE must be local, colab or smoke, not {NAME!r}")
SMOKE = NAME == "smoke"
_sfx = "_smoke" if SMOKE else ""

RUNS = ROOT / f"runs{_sfx}"            # checkpoints, sample grids, train logs, stage markers
RESULTS = ROOT / f"results{_sfx}"      # json/jsonl results, figures, RESULTS.md
SYNTH = ROOT / "data" / f"synth{_sfx}"  # synthetic defect pools
FIGURES = RESULTS / "figures"

_P = {
    "local": dict(
        cifar_steps=20000, cifar_bs=64, celeba_steps=25000, celeba_bs=32, celeba_limit=None,
        inpaint_steps=18000, inpaint_bs=12, ckpt_every=2000,
        n_eval=1000, n_eval_ddpm=1000, n_eval_celeba_ddpm=500, eval_batch=250,
        synth_multiple=4.0, synth_steps=50,
        sd_base="stable-diffusion-v1-5/stable-diffusion-v1-5", sd_res=384, sd_lora_steps=1200, sd_lora_bs=2, sd_steps=25,
        cls_steps=500, det_steps=800, cls_seeds=[0, 1, 2], det_seeds=[0, 1],
    ),
    "colab": dict(
        cifar_steps=30000, cifar_bs=128, celeba_steps=25000, celeba_bs=64, celeba_limit=None,
        inpaint_steps=16000, inpaint_bs=24, ckpt_every=1000,
        n_eval=5000, n_eval_ddpm=2000, n_eval_celeba_ddpm=1000, eval_batch=500,
        synth_multiple=4.0, synth_steps=50,
        sd_base="stable-diffusion-v1-5/stable-diffusion-v1-5", sd_res=512, sd_lora_steps=1500, sd_lora_bs=4, sd_steps=30,
        cls_steps=500, det_steps=800, cls_seeds=[0, 1, 2, 3, 4], det_seeds=[0, 1, 2],
    ),
    "smoke": dict(
        cifar_steps=40, cifar_bs=16, celeba_steps=40, celeba_bs=8, celeba_limit=2000,
        inpaint_steps=40, inpaint_bs=4, ckpt_every=20,
        n_eval=64, n_eval_ddpm=16, n_eval_celeba_ddpm=16, eval_batch=32,
        synth_multiple=0.5, synth_steps=5,
        sd_base="hf-internal-testing/tiny-stable-diffusion-pipe", sd_res=64, sd_lora_steps=5, sd_lora_bs=2, sd_steps=3,
        cls_steps=5, det_steps=5, cls_seeds=[0], det_seeds=[0],
    ),
}
P = _P[NAME]


def tiny_net(net: dict) -> dict:
    """Shrink a network config for smoke runs (keeps its resolution, conditioning and level count)."""
    if not SMOKE:
        return net
    return {**net, "base_channels": 16}


def use_amp() -> bool:
    """fp16 autocast only where it is fast *and* numerically sound: tensor-core GPUs, not the GTX 16xx series."""
    import torch
    if not torch.cuda.is_available():
        return False
    name = torch.cuda.get_device_name(0)
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 7 and "GTX 16" not in name and os.environ.get("DFS_AMP", "1") != "0"
