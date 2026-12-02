"""Train the class-conditional, mask-conditioned defect inpainting diffusion model on MVTec AD dev defects.

    python scripts/train_inpaint.py --max-minutes 150     # rerun to resume (exit code 75 = budget hit, not finished)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from dfs import profile
from dfs.data import save_grid
from dfs.mvtec import CROP, InpaintSource, generator_labels
from dfs.samplers import ddim_sample, make_denoiser
from dfs.trainer import train
from dfs.unet import UNetConfig

ROOT = Path(__file__).resolve().parents[1]
NET = dict(image_size=CROP, in_channels=3 + 1 + 3, base_channels=32, channel_mult=(1, 2, 3, 4, 4), num_res_blocks=2,
           attn_resolutions=(16,), dropout=0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=profile.P["inpaint_steps"])
    ap.add_argument("--batch-size", type=int, default=profile.P["inpaint_bs"])
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--run-dir", default=str(profile.RUNS / "mvtec_inpaint"))
    args = ap.parse_args()

    device = "cuda"
    torch.manual_seed(0)
    src = InpaintSource(device)
    labels = generator_labels()
    print(f"{len(src.items)} dev defect images, {len(labels)} generator classes: {labels}", flush=True)
    cfg = UNetConfig(**profile.tiny_net(NET), num_classes=len(labels))
    fixed = src.batch(16 if not profile.SMOKE else 4)  # fixed preview batch

    def sample_fn(ema_model, diff, step, out):
        g = torch.Generator(device).manual_seed(0)
        mask = fixed["cond"][:, :1]
        den = make_denoiser(ema_model, fixed["y"], guidance=2.0, cond=fixed["cond"])
        x = ddim_sample(diff, den, fixed["x0"].shape, device, steps=50, generator=g,
                        known=(fixed["x0"], 1 - mask))
        # rows: real | masked context | generated
        save_grid(torch.cat([fixed["x0"], fixed["x0"] * (1 - mask) + mask * 0.0, x]), out / "samples" / f"step{step:07d}.png", nrow=len(mask))

    done = train(Path(args.run_dir), cfg, src.batch, schedule="cosine", steps=args.steps, batch_size=args.batch_size,
                 max_minutes=args.max_minutes, sample_fn=sample_fn, sample_every=3000 if not profile.SMOKE else args.steps,
                 ckpt_every=min(1000, profile.P["ckpt_every"]), log_every=100 if not profile.SMOKE else 10,
                 meta={"task": "mvtec_inpaint", "labels": [list(l) for l in labels]})
    sys.exit(0 if done else 75)


if __name__ == "__main__":
    main()
