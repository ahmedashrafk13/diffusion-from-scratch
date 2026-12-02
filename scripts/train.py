"""Train a from-scratch diffusion model from a named preset.

    python scripts/train.py --preset cifar10_cond_cosine --max-minutes 120
    python scripts/train.py --preset cifar10_cond_cosine            # rerun = resume from runs/<preset>/last.pt

Steps / batch size come from the run profile (dfs/profile.py, DFS_PROFILE=local|colab|smoke).
Exit code 75 means "stopped on the --max-minutes budget, not finished": rerun to resume.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from dfs import profile
from dfs.data import ArraySource, load_celeba64, load_cifar10, save_grid
from dfs.samplers import ddim_sample, make_denoiser
from dfs.trainer import train
from dfs.unet import UNetConfig

# Sized for a 4 GB GTX 1650 in fp32 (its fp16 cuDNN path is slower than fp32): ~7-8M params each.
CIFAR_NET = dict(image_size=32, base_channels=64, channel_mult=(1, 2, 2), num_res_blocks=2, attn_resolutions=(16,),
                 dropout=0.1, num_classes=10)
CELEBA_NET = dict(image_size=64, base_channels=64, channel_mult=(1, 1, 2, 2), num_res_blocks=2, attn_resolutions=(16,),
                  dropout=0.1, num_classes=0)

P = profile.P
PRESETS = {
    # schedule experiment: identical except the beta schedule
    "cifar10_cond_cosine": dict(data="cifar10", net=profile.tiny_net(CIFAR_NET), schedule="cosine",
                                steps=P["cifar_steps"], batch_size=P["cifar_bs"]),
    # match_steps: train exactly as many steps as the cosine run reached (it may stop early on its time budget)
    "cifar10_cond_linear": dict(data="cifar10", net=profile.tiny_net(CIFAR_NET), schedule="linear",
                                steps=P["cifar_steps"], batch_size=P["cifar_bs"], match_steps="cifar10_cond_cosine"),
    "celeba64_uncond": dict(data="celeba64", net=profile.tiny_net(CELEBA_NET), schedule="cosine",
                            steps=P["celeba_steps"], batch_size=P["celeba_bs"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=PRESETS)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--run-dir")
    args = ap.parse_args()

    p = PRESETS[args.preset]
    steps = args.steps or p["steps"]
    ref = profile.RUNS / p.get("match_steps", "") / "last.pt"
    if not args.steps and "match_steps" in p and ref.exists():
        steps = torch.load(ref, map_location="cpu", weights_only=False)["step"]
        print(f"matching {p['match_steps']}: {steps} steps", flush=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    images, labels = load_cifar10(True) if p["data"] == "cifar10" else load_celeba64()
    if p["data"] == "celeba64" and P["celeba_limit"]:
        images = images[:P["celeba_limit"]]
    src = ArraySource(images, labels, device)
    cfg = UNetConfig(**p["net"])
    run_dir = Path(args.run_dir or profile.RUNS / args.preset)

    def batch_fn(bs):
        x, y = src.batch(bs)
        return {"x0": x, "y": y}

    def sample_fn(ema_model, diff, step, out):
        g = torch.Generator(device).manual_seed(0)
        n = 64 if not profile.SMOKE else 20
        y = torch.arange(n, device=device) % cfg.num_classes if cfg.num_classes else None
        den = make_denoiser(ema_model, y, guidance=2.0 if y is not None else 1.0)
        x = ddim_sample(diff, den, (n, 3, cfg.image_size, cfg.image_size), device, steps=50, generator=g)
        save_grid(x, out / "samples" / f"step{step:07d}.png", nrow=8 if cfg.num_classes == 0 else 10)

    done = train(run_dir, cfg, batch_fn, schedule=p["schedule"], steps=steps, batch_size=p["batch_size"],
                 max_minutes=args.max_minutes, meta={"preset": args.preset, "data": p["data"]}, sample_fn=sample_fn,
                 sample_every=5000 if not profile.SMOKE else steps, ckpt_every=P["ckpt_every"],
                 log_every=100 if not profile.SMOKE else 10)
    sys.exit(0 if done else 75)


if __name__ == "__main__":
    main()
