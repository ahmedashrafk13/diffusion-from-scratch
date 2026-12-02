"""Build the synthetic defect pools used downstream: 4x the real dev defect count per category, for both the
diffusion generator and the cut-paste baseline.

    python scripts/synthesize.py [--ckpt runs/mvtec_inpaint/last.pt] [--guidance 2.0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from dfs import profile
from dfs.mvtec import CATEGORIES, load_category, split
from dfs.synth import synthesize
from dfs.trainer import load_model

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(profile.RUNS / "mvtec_inpaint" / "last.pt"))
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=profile.P["synth_steps"])
    ap.add_argument("--multiple", type=float, default=profile.P["synth_multiple"])
    ap.add_argument("--methods", nargs="+", default=["diffusion", "cutpaste"], choices=["diffusion", "cutpaste", "sd"])
    args = ap.parse_args()
    model = diff = None
    if "diffusion" in args.methods:
        model, diff, meta = load_model(args.ckpt)
        print(f"generator at step {meta['step']}", flush=True)
    out = profile.SYNTH
    out.mkdir(parents=True, exist_ok=True)
    for cat in CATEGORIES:
        d = load_category(cat)
        n_def = int(sum(d["defects"][i] != "good" for i in split(cat)["dev"]))
        n = max(4, int(round(args.multiple * n_def)))
        for method in args.methods:
            pool = synthesize(cat, n, model, diff, method=method, seed=0, steps=args.steps, guidance=args.guidance,
                              batch=4 if method == "sd" else 16)
            np.savez_compressed(out / f"{cat}_{method}.npz", **pool)
            rows = 2 if len(pool["images"]) >= 16 else 1
            cols = min(8, len(pool["images"]) // rows)
            grid = np.concatenate([np.concatenate(list(pool["images"][r * cols:(r + 1) * cols]), 1) for r in range(rows)], 0)
            figs = profile.FIGURES
            figs.mkdir(parents=True, exist_ok=True)
            Image.fromarray(grid).save(figs / f"synth_{cat}_{method}.png")
            print(f"{cat}/{method}: {n} images", flush=True)


if __name__ == "__main__":
    main()
