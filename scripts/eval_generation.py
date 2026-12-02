"""Generation experiments: sampler, schedule, guidance; plus sample grids, interpolations and trajectories.

    python scripts/eval_generation.py samplers   # DDPM-1000 vs DDIM-{20,50,100} (+ eta=1) on CIFAR-10 cosine
    python scripts/eval_generation.py schedule   # linear vs cosine model, DDIM-50
    python scripts/eval_generation.py guidance   # w sweep: FID / KID / CLIP Score / diversity
    python scripts/eval_generation.py celeba     # CelebA-64 DDPM vs DDIM
    python scripts/eval_generation.py synth      # realism of the synthetic defect pools (KID of defect crops)
    python scripts/eval_generation.py figures    # grids, guidance strip, slerp interpolations, x0 trajectory

All FID/KID numbers use N generated samples vs 10k real training images (FID-N, N from the run profile).
FID is biased upward at small N, so rows with a different N also carry `fid_at_nsmall`, the FID of their
first n_small samples, which is the column to compare across samplers. KID is unbiased in N.
Results merge into results/generation.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from dfs import profile
from dfs.data import CIFAR10_CLASSES, load_celeba64, load_cifar10, save_grid, to_uint8
from dfs.metrics import clip_score, feature_stats_cache, frechet_distance, inception_features, kernel_inception_distance
from dfs.samplers import ddim_sample, ddpm_sample, make_denoiser, slerp
from dfs.trainer import load_model

ROOT = Path(__file__).resolve().parents[1]
RES = profile.RESULTS
FIG = profile.FIGURES
DEV = "cuda"
N = profile.P["n_eval"]
N_REF = 10000 if not profile.SMOKE else 500


def real_feats(name):
    if name == "cifar10":
        x, _ = load_cifar10(True)
    else:
        x, _ = load_celeba64()
    sel = np.random.default_rng(0).choice(len(x), N_REF, replace=False)
    return feature_stats_cache(RES / "cache" / f"{name}_real{N_REF}_incep.npy", np.asarray(x[np.sort(sel)]))


def generate(model, diff, n, sampler="ddim", steps=50, eta=0.0, guidance=1.0, seed=0, batch=None):
    batch = batch or profile.P["eval_batch"]
    out, labels = [], []
    t0 = time.time()
    for i in range(0, n, batch):
        b = min(batch, n - i)
        g = torch.Generator(DEV).manual_seed(seed * 7919 + i)
        y = (torch.arange(i, i + b, device=DEV) % model.cfg.num_classes) if model.cfg.num_classes else None
        den = make_denoiser(model, y, guidance=guidance)
        shape = (b, 3, model.cfg.image_size, model.cfg.image_size)
        x = ddpm_sample(diff, den, shape, DEV, generator=g) if sampler == "ddpm" else \
            ddim_sample(diff, den, shape, DEV, steps=steps, eta=eta, generator=g)
        out.append(to_uint8(x)); labels.append(None if y is None else y.cpu().numpy())
    imgs = np.concatenate(out)
    sec = (time.time() - t0) / n
    return imgs, (None if labels[0] is None else np.concatenate(labels)), sec


@torch.no_grad()
def diversity(imgs, labels):
    """Mean pairwise cosine distance of CLIP image embeddings within each class (higher = more diverse)."""
    from dfs.metrics import _clip
    model, _ = _clip(DEV)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEV)[:, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEV)[:, None, None]
    embs = []
    for i in range(0, len(imgs), 200):
        x = torch.from_numpy(imgs[i:i + 200]).to(DEV).permute(0, 3, 1, 2).float() / 255
        x = (F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1) - mean) / std
        embs.append(F.normalize(model.encode_image(x).float(), dim=-1))
    e = torch.cat(embs)
    ds = []
    for c in np.unique(labels):
        ec = e[torch.from_numpy(labels == c).to(DEV)]
        sim = ec @ ec.T
        k = len(ec)
        ds.append(1 - (sim.sum() - k) / (k * (k - 1)))
    return float(torch.stack(ds).mean())


def score(imgs, labels, ref, with_clip=True, n_small=None):
    f = inception_features(imgs, DEV)
    kid, kid_sd = kernel_inception_distance(ref, f, subset_size=min(1000, len(f)))
    r = {"fid": frechet_distance(ref, f), "kid_x1e3": kid * 1e3, "kid_sd_x1e3": kid_sd * 1e3, "n": len(imgs)}
    if n_small:  # equal-N FID so rows generated at different N stay comparable
        r["fid_at_nsmall"] = frechet_distance(ref, f[:n_small]) if len(f) > n_small else r["fid"]
        r["n_small"] = min(n_small, len(f))
    if with_clip and labels is not None:
        r["clip_score"] = clip_score(imgs, [f"a photo of a {CIFAR10_CLASSES[c]}" for c in labels], DEV)
        r["clip_diversity"] = diversity(imgs, labels)
    return r


def save_results(section, rows):
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / "generation.json"
    data = json.loads(p.read_text()) if p.exists() else {}
    data[section] = rows
    p.write_text(json.dumps(data, indent=2))
    for k, v in rows.items():
        print(section, k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()}, flush=True)


def previous(section, train_step):
    """Rows of `section` already saved for this checkpoint, so a rerun after a disconnect skips them."""
    p = RES / "generation.json"
    rows = json.loads(p.read_text()).get(section, {}) if p.exists() else {}
    keep = {k: v for k, v in rows.items() if v.get("train_step") == train_step}
    if keep:
        print(f"{section}: reusing {len(keep)} finished row(s): {', '.join(keep)}", flush=True)
    return keep


def ckpt(name):
    return profile.RUNS / name / "last.pt"


def exp_samplers():
    model, diff, meta = load_model(ckpt("cifar10_cond_cosine"))
    ref = real_feats("cifar10")
    prev = previous("samplers_cifar10_w1", meta["step"])
    rows = {}
    nd = profile.P["n_eval_ddpm"]
    for label, kw, n in [("DDIM-20", dict(steps=20), N), ("DDIM-50", dict(steps=50), N), ("DDIM-100", dict(steps=100), N),
                         ("DDIM-50 eta=1", dict(steps=50, eta=1.0), N), ("DDPM-1000", dict(sampler="ddpm"), nd)]:
        if label in prev:
            rows[label] = prev[label]
            continue
        imgs, y, sec = generate(model, diff, n, guidance=1.0, **kw)
        rows[label] = {**score(imgs, y, ref, n_small=nd if nd < N else None), "sec_per_img": sec,
                       "train_step": meta["step"]}
        save_grid(torch.from_numpy(imgs[:100]).permute(0, 3, 1, 2).float() / 127.5 - 1, FIG / f"cifar_sampler_{label.replace(' ', '_').replace('=', '')}.png", nrow=10)
        save_results("samplers_cifar10_w1", rows)


def exp_schedule():
    ref = real_feats("cifar10")
    rows = {}
    for sched in ["linear", "cosine"]:
        model, diff, meta = load_model(ckpt(f"cifar10_cond_{sched}"))
        prev = previous("schedule_cifar10_ddim50", meta["step"])
        for w in [1.0, 2.0]:
            if f"{sched} w={w:g}" in prev:
                rows[f"{sched} w={w:g}"] = prev[f"{sched} w={w:g}"]
                continue
            imgs, y, sec = generate(model, diff, N, steps=50, guidance=w)
            rows[f"{sched} w={w:g}"] = {**score(imgs, y, ref), "train_step": meta["step"]}
            save_results("schedule_cifar10_ddim50", rows)
        log = [json.loads(l) for l in (profile.RUNS / f"cifar10_cond_{sched}" / "train_log.jsonl").read_text().splitlines()]
        rows[f"{sched} w=1"]["final_train_loss"] = float(np.mean([r["loss"] for r in log[-10:]]))
    save_results("schedule_cifar10_ddim50", rows)


def exp_guidance():
    model, diff, meta = load_model(ckpt("cifar10_cond_cosine"))
    ref = real_feats("cifar10")
    prev = previous("guidance_cifar10_ddim50", meta["step"])
    rows = {}
    for w in [0.0, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5]:
        if f"w={w:g}" in prev:
            rows[f"w={w:g}"] = prev[f"w={w:g}"]
            continue
        imgs, y, _ = generate(model, diff, N, steps=50, guidance=w)
        r = {**score(imgs, y, ref), "train_step": meta["step"]}
        if w == 0.0:  # unconditional samples: CLIP vs the label they were *not* conditioned on is still informative
            r["note"] = "unconditional (null token); clip_score measured against the batch's nominal labels"
        rows[f"w={w:g}"] = r
        save_results("guidance_cifar10_ddim50", rows)


def exp_celeba():
    model, diff, meta = load_model(ckpt("celeba64_uncond"))
    ref = real_feats("celeba64")
    prev = previous("celeba64_samplers", meta["step"])
    rows = {}
    nd = profile.P["n_eval_celeba_ddpm"]  # DDPM is 20x slower than DDIM-50, so it gets fewer samples
    bs = max(8, profile.P["eval_batch"] // 2)
    for label, kw, n in [("DDIM-20", dict(steps=20), N), ("DDIM-50", dict(steps=50), N), ("DDIM-100", dict(steps=100), N),
                         ("DDPM-1000", dict(sampler="ddpm"), nd)]:
        if label in prev:
            rows[label] = prev[label]
            continue
        imgs, _, sec = generate(model, diff, n, batch=bs, **kw)
        rows[label] = {**score(imgs, None, ref, with_clip=False, n_small=nd if nd < N else None), "sec_per_img": sec,
                       "train_step": meta["step"]}
        save_results("celeba64_samplers", rows)


def _defect_crops(images, masks, size=128):
    """Square crop centred on each image's defect mask (the part that differs between methods), resized to `size`."""
    out = []
    for img, m in zip(images, masks):
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        half = int(np.clip(max(np.ptp(ys), np.ptp(xs)) // 2 + 16, 32, img.shape[0] // 2))
        top = int(np.clip(cy - half, 0, img.shape[0] - 2 * half))
        left = int(np.clip(cx - half, 0, img.shape[1] - 2 * half))
        c = torch.from_numpy(np.ascontiguousarray(img[top:top + 2 * half, left:left + 2 * half])).permute(2, 0, 1)[None].float()
        out.append(F.interpolate(c, size=(size, size), mode="area")[0].round().byte().permute(1, 2, 0).numpy())
    return np.stack(out)


def exp_synth():
    """How real do the synthetic defects look? KID between defect-region crops of each synthetic pool and crops of
    the *holdout* real defects (which neither the generators nor any downstream model ever trains on).
    Reference rows: real dev defects (real-vs-real floor) and the same windows cut from good images (no defect)."""
    from dfs.mvtec import CATEGORIES, load_category, split
    rows = {}
    real_h, real_d, good = [], [], []
    for cat in CATEGORIES:
        d = load_category(cat)
        sp = split(cat)
        hold = [i for i in sp["holdout"] if d["defects"][i] != "good"]
        devd = [i for i in sp["dev"] if d["defects"][i] != "good"]
        goods = [i for i in sp["dev"] if d["defects"][i] == "good"]
        real_h.append(_defect_crops(d["images"][hold], d["masks"][hold]))
        real_d.append(_defect_crops(d["images"][devd], d["masks"][devd]))
        pick = np.random.default_rng(0).choice(goods, len(hold), replace=len(goods) < len(hold))
        good.append(_defect_crops(d["images"][pick], d["masks"][hold]))  # holdout defect windows, cut from good images
    ref = inception_features(np.concatenate(real_h), DEV)
    sources = {"real dev defects (floor)": np.concatenate(real_d),
               "good images, same windows (no defect)": np.concatenate(good)}
    for method, label in [("diffusion", "diffusion inpainting (ours)"), ("cutpaste", "cut-paste baseline"),
                          ("sd", "SD 1.5 + LoRA + inpaint ControlNet")]:
        pools = [profile.SYNTH / f"{c}_{method}.npz" for c in CATEGORIES]
        if all(p.exists() for p in pools):
            ims = []
            for p in pools:
                z = np.load(p)
                ims.append(_defect_crops(z["images"], z["masks"]))
            sources[label] = np.concatenate(ims)
    for label, crops in sources.items():
        f = inception_features(crops, DEV)
        m = min(len(f), len(ref))
        kid, sd = kernel_inception_distance(ref, f, subsets=100, subset_size=m)
        rows[label] = {"kid_x1e3": kid * 1e3, "kid_sd_x1e3": sd * 1e3, "n": len(crops), "n_ref": len(ref)}
        save_results("synth_defect_realism", rows)
    # one row of crops per source, in table order
    grid = np.concatenate([c[np.random.default_rng(1).choice(len(c), 8, replace=len(c) < 8)] for c in sources.values()])
    save_grid(torch.from_numpy(grid).permute(0, 3, 1, 2).float() / 127.5 - 1, FIG / "synth_defect_crops.png", nrow=8)


@torch.no_grad()
def figures():
    FIG.mkdir(parents=True, exist_ok=True)
    model, diff, _ = load_model(ckpt("cifar10_cond_cosine"))
    # 1. class-conditional grid: rows = classes
    g = torch.Generator(DEV).manual_seed(1)
    y = torch.arange(10, device=DEV).repeat_interleave(10)
    x = ddim_sample(diff, make_denoiser(model, y, 2.0), (100, 3, 32, 32), DEV, steps=50, generator=g)
    save_grid(x, FIG / "cifar10_classes_w2.png", nrow=10)
    # 2. guidance strip: same noise, w varies along columns
    ws = [0, 1, 2, 3, 5, 7.5]
    xT = torch.randn(8, 3, 32, 32, device=DEV, generator=torch.Generator(DEV).manual_seed(3))
    yy = torch.tensor([0, 1, 2, 3, 5, 7, 8, 9], device=DEV)
    cols = [ddim_sample(diff, make_denoiser(model, yy, w), xT.shape, DEV, steps=50, x_T=xT) for w in ws]
    save_grid(torch.stack(cols, 1).flatten(0, 1), FIG / "cifar10_guidance_strip.png", nrow=len(ws))
    # 3. slerp interpolation in x_T with deterministic DDIM (same class per row)
    rows = []
    for r, c in enumerate([1, 3, 7, 8]):
        gg = torch.Generator(DEV).manual_seed(100 + r)
        a, b = torch.randn(3, 32, 32, device=DEV, generator=gg), torch.randn(3, 32, 32, device=DEV, generator=gg)
        z = torch.stack([slerp(a, b, w) for w in np.linspace(0, 1, 10)])
        rows.append(ddim_sample(diff, make_denoiser(model, torch.full((10,), c, device=DEV), 2.0), z.shape, DEV, steps=50, x_T=z))
    save_grid(torch.cat(rows), FIG / "cifar10_interpolation.png", nrow=10)
    # 4. x0-prediction trajectory along DDIM
    from dfs.samplers import ddim_timesteps
    seq = ddim_timesteps(diff.T, 50)
    traj = []
    yv = torch.arange(8, device=DEV)
    den = make_denoiser(model, yv, 2.0)
    x = torch.randn(8, 3, 32, 32, device=DEV, generator=torch.Generator(DEV).manual_seed(9))
    pairs = list(zip(reversed(seq), [*reversed(seq[:-1]), -1]))
    for k, (i, j) in enumerate(pairs):
        t = torch.full((8,), i, device=DEV, dtype=torch.long)
        eps = den(x, t)
        x0 = diff.predict_x0(x, t, eps).clamp(-1, 1)
        eps = diff.predict_eps(x, t, x0)
        ap = diff.alphas_cumprod[j].float().to(DEV) if j >= 0 else torch.tensor(1.0, device=DEV)
        if k % 7 == 0 or j < 0:
            traj.append(torch.cat([x.clamp(-1, 1), x0]))
        x = ap.sqrt() * x0 + (1 - ap).sqrt() * eps
    save_grid(torch.stack(traj, 1).flatten(0, 1), FIG / "cifar10_trajectory_xt_and_x0hat.png", nrow=len(traj))
    # 5. CelebA grid + interpolation
    if ckpt("celeba64_uncond").exists():
        m2, d2, _ = load_model(ckpt("celeba64_uncond"))
        x = ddim_sample(d2, make_denoiser(m2), (64, 3, 64, 64), DEV, steps=50, generator=torch.Generator(DEV).manual_seed(0))
        save_grid(x, FIG / "celeba64_samples.png", nrow=8)
        rows = []
        for r in range(4):
            gg = torch.Generator(DEV).manual_seed(200 + r)
            a, b = torch.randn(3, 64, 64, device=DEV, generator=gg), torch.randn(3, 64, 64, device=DEV, generator=gg)
            z = torch.stack([slerp(a, b, w) for w in np.linspace(0, 1, 8)])
            rows.append(ddim_sample(d2, make_denoiser(m2), z.shape, DEV, steps=50, x_T=z))
        save_grid(torch.cat(rows), FIG / "celeba64_interpolation.png", nrow=8)
    # 6. schedule side-by-side, same noise
    if ckpt("cifar10_cond_linear").exists():
        xT = torch.randn(40, 3, 32, 32, device=DEV, generator=torch.Generator(DEV).manual_seed(5))
        y = torch.arange(10, device=DEV).repeat(4)
        outs = []
        for s in ["linear", "cosine"]:
            m, d, _ = load_model(ckpt(f"cifar10_cond_{s}"))
            outs.append(ddim_sample(d, make_denoiser(m, y, 2.0), xT.shape, DEV, steps=50, x_T=xT))
        save_grid(torch.cat(outs), FIG / "cifar10_linear_top_cosine_bottom.png", nrow=10)
    print("figures written to", FIG)


if __name__ == "__main__":
    {"samplers": exp_samplers, "schedule": exp_schedule, "guidance": exp_guidance, "celeba": exp_celeba,
     "synth": exp_synth, "figures": figures}[sys.argv[1]]()
