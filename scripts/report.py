"""Aggregate results/*.json(l) into results/RESULTS.md, the downstream ratio plots, and the README results section.

    python scripts/report.py

The headline is the downstream table: for every synthetic-data arm, the change in holdout macro-F1 / mAP@0.5
relative to the real-only baseline, paired by (category, seed) and reported as mean ± standard error. A change
whose interval straddles zero is reported as "no detectable effect", whichever way the point estimate leans.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dfs import profile

ROOT = Path(__file__).resolve().parents[1]
RES = profile.RESULTS
ARM_NAMES = {
    "real": "real only (baseline)",
    "diff@0.5": "+ diffusion 0.5x", "diff@1": "+ diffusion 1x", "diff@2": "+ diffusion 2x", "diff@4": "+ diffusion 4x",
    "cut@1": "+ cut-paste 1x", "sd@1": "+ SD-LoRA 1x", "diffonly@1": "diffusion 1x *instead of* real defects",
}


def fmt(v, d=2):
    return "-" if v is None else f"{v:.{d}f}"


# ------------------------------------------------------------------ generation
def gen_tables(lines):
    p = RES / "generation.json"
    if not p.exists():
        lines += ["_No generation results yet._", ""]
        return
    g = json.loads(p.read_text())
    titles = {
        "samplers_cifar10_w1": ("CIFAR-10 32x32, class-conditional, cosine schedule, w=1: DDPM vs DDIM",
                                "`fid_at_nsmall` compares every sampler at the DDPM row's N."),
        "schedule_cifar10_ddim50": ("CIFAR-10: linear vs cosine beta schedule (same network, same steps, DDIM-50)", ""),
        "guidance_cifar10_ddim50": ("CIFAR-10: classifier-free guidance scale vs quality and diversity (DDIM-50)",
                                    "w=0 is the unconditional (null-token) model, w=1 plain conditional. "
                                    "`clip_diversity` = mean pairwise CLIP cosine distance within a class."),
        "celeba64_samplers": ("CelebA 64x64, unconditional: DDPM vs DDIM", ""),
    }
    for key, (title, note) in titles.items():
        if key not in g:
            continue
        rows = g[key]
        cols = [c for c in ["fid", "fid_at_nsmall", "kid_x1e3", "clip_score", "clip_diversity", "sec_per_img",
                            "final_train_loss", "n", "train_step"] if any(c in r for r in rows.values())]
        lines += [f"### {title}", ""] + ([note, ""] if note else [])
        lines += ["| setting | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for k, r in rows.items():
            cells = []
            for c in cols:
                v = r.get(c)
                cells.append(str(v) if isinstance(v, int) else fmt(v, 4 if c == "sec_per_img" else 3 if c == "clip_diversity" else 2))
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
        lines.append("")
    if "synth_defect_realism" in g:
        lines += ["### Synthetic defect realism (KID x1e3 vs holdout real defect crops, lower = more real)", "",
                  "Crops are centred on the defect mask. The two reference rows bracket the scale: real dev defects "
                  "(what a perfect generator would score) and the same windows cut from good images (no defect at all).", "",
                  "| source | KID x1e3 | sd | n |", "|---|---|---|---|"]
        for k, r in g["synth_defect_realism"].items():
            lines.append(f"| {k} | {fmt(r['kid_x1e3'])} | {fmt(r['kid_sd_x1e3'])} | {r['n']} |")
        lines.append("")


# ------------------------------------------------------------------ downstream
def load_down(task):
    p = RES / f"downstream_{task}.jsonl"
    if not p.exists():
        return []
    rows = []
    for l in p.read_text().splitlines():
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:  # a line cut off by a disconnect; downstream.py drops it on its next run
            pass
    return rows


def paired_deltas(recs, metric):
    """{arm: (mean delta, standard error, n pairs)} with pairs = (category, seed) runs that also have a real-only run."""
    base = {(r["cat"], r["seed"]): r[metric] for r in recs if r["arm"] == "real"}
    out = {}
    for arm in dict.fromkeys(r["arm"] for r in recs):
        if arm == "real":
            continue
        d = [r[metric] - base[r["cat"], r["seed"]] for r in recs if r["arm"] == arm and (r["cat"], r["seed"]) in base]
        if d:
            se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
            out[arm] = (float(np.mean(d)), se, len(d))
    return out


def verdict(mu, se):
    if not np.isfinite(se):
        return "single run"
    if mu - 2 * se > 0:
        return "**helps**"
    if mu + 2 * se < 0:
        return "**hurts**"
    return "no detectable effect"


def headline(lines, cls, det):
    if not cls and not det:
        lines += ["_No downstream results yet._", ""]
        return
    lines += ["### Headline: change vs real-only training (paired by category and seed, mean ± SE)", "",
              "\"helps\"/\"hurts\" = the ±2 SE interval excludes zero.", "",
              "| arm | Δ macro-F1 (cls) | verdict | Δ mAP@0.5 (det) | verdict |", "|---|---|---|---|---|"]
    dc = paired_deltas(cls, "macro_f1") if cls else {}
    dd = paired_deltas(det, "map50") if det else {}
    for arm in [a for a in ARM_NAMES if a != "real" and (a in dc or a in dd)]:
        cells = []
        for d in (dc, dd):
            if arm in d:
                mu, se, n = d[arm]
                cells += [f"{mu:+.3f} ± {se:.3f} (n={n})", verdict(mu, se)]
            else:
                cells += ["-", "-"]
        lines.append(f"| {ARM_NAMES[arm]} | " + " | ".join(cells) + " |")
    lines.append("")


def down_tables(lines, recs, task, metrics):
    if not recs:
        return None
    cats = list(dict.fromkeys(r["cat"] for r in recs))
    arms = [a for a in ARM_NAMES if any(r["arm"] == a for r in recs)]
    agg = {}
    for c in cats:
        for a in arms:
            rs = [r for r in recs if r["cat"] == c and r["arm"] == a]
            if rs:
                agg[c, a] = {m: (np.mean([r[m] for r in rs]), np.std([r[m] for r in rs]), len(rs)) for m in metrics}
    name = {"cls": "Defect classification (ResNet-18, holdout)", "det": "Defect detection (Faster R-CNN MobileNetV3-FPN, holdout)"}[task]
    for m in metrics:
        lines += [f"#### {name}: {m} (mean ± sd over seeds)", "",
                  "| arm | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
        for a in arms:
            cells = []
            for c in cats:
                if (c, a) not in agg:
                    cells.append("-"); continue
                mu, sd, n = agg[c, a][m]
                cells.append(f"{mu:.3f} ± {sd:.3f}")
            lines.append(f"| {ARM_NAMES[a]} | " + " | ".join(cells) + " |")
        lines.append("")
    return agg, cats, arms


def plot(agg_cats_arms, metric, fname, ylabel):
    if agg_cats_arms is None:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    agg, cats, arms = agg_cats_arms
    ratios = [0, 0.5, 1, 2, 4]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for c in cats:
        xs, ys, es = [], [], []
        for r in ratios:
            a = "real" if r == 0 else f"diff@{r:g}"
            if (c, a) in agg:
                mu, sd, _ = agg[c, a][metric]
                xs.append(r); ys.append(mu); es.append(sd)
        line = ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=f"{c}: + diffusion")
        for arm, mk, dx in [("cut@1", "s", 0.08), ("sd@1", "^", 0.16)]:
            if (c, arm) in agg:
                mu, sd, _ = agg[c, arm][metric]
                ax.errorbar([1 + dx], [mu], yerr=[sd], marker=mk, color=line[0].get_color(), alpha=0.55, capsize=3,
                            linestyle="none", label=f"{c}: {ARM_NAMES[arm][2:]}")
    ax.set_xlabel("synthetic : real defect ratio (0 = real only)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ratios)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    (RES / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RES / "figures" / fname)
    plt.close(fig)


# ------------------------------------------------------------------ README
FIGURES = [
    ("downstream_cls_macro_f1.png", "Downstream classification vs synthetic ratio"),
    ("downstream_det_map50.png", "Downstream detection vs synthetic ratio"),
    ("synth_defect_crops.png", "Defect crops, one row per source: real dev, good (no defect), diffusion, cut-paste, SD"),
    ("cifar10_classes_w2.png", "CIFAR-10 class-conditional samples (rows = classes, w=2, DDIM-50)"),
    ("cifar10_guidance_strip.png", "Same noise, guidance w = 0, 1, 2, 3, 5, 7.5 left to right"),
    ("cifar10_interpolation.png", "Spherical interpolation between two x_T, deterministic DDIM"),
    ("cifar10_trajectory_xt_and_x0hat.png", "DDIM trajectory: x_t (top half) and predicted x_0 (bottom half)"),
    ("cifar10_linear_top_cosine_bottom.png", "Linear (top 4 rows) vs cosine (bottom 4 rows) schedule, same noise"),
    ("celeba64_samples.png", "CelebA 64x64 unconditional samples"),
    ("celeba64_interpolation.png", "CelebA latent interpolation"),
    ("sd_controlnet.png", "Stable Diffusion + ControlNet: edge, pose, mask"),
    ("sd_lora_vs_base.png", "Inpaint ControlNet: base SD vs MVTec LoRA, same seed"),
]


def update_readme(body: str):
    readme = ROOT / "README.md"
    if profile.SMOKE or not readme.exists():
        return
    figs = ["", "### Figures", ""]
    for f, cap in FIGURES:
        if (RES / "figures" / f).exists():
            figs += [f"**{cap}**", "", f"![{cap}](results/figures/{f})", ""]
    block = "<!-- RESULTS:START -->\n" + body + "\n".join(figs) + "\n<!-- RESULTS:END -->"
    text = readme.read_text(encoding="utf-8")
    text = re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->", lambda _: block, text, flags=re.S)
    readme.write_text(text, encoding="utf-8")
    print("README results section updated")


def main():
    cls, det = load_down("cls"), load_down("det")
    lines = ["## Downstream: does synthetic defect data help?", ""]
    headline(lines, cls, det)
    agg_c = down_tables(lines, cls, "cls", ["macro_f1", "acc", "defect_auroc"])
    agg_d = down_tables(lines, det, "det", ["map50", "map"])
    plot(agg_c, "macro_f1", "downstream_cls_macro_f1.png", "holdout macro-F1")
    plot(agg_d, "map50", "downstream_det_map50.png", "holdout mAP@0.5")
    lines += ["## Generation", "",
              f"_FID/KID: N generated samples vs 10k real images (FID-N with N stated; comparable only at equal N, "
              f"not FID-50k). Profile: `{profile.NAME}`._", ""]
    gen_tables(lines)
    body = "\n".join(lines) + "\n"
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "RESULTS.md").write_text("# Results\n\n_Generated by `scripts/report.py`._\n\n" + body, encoding="utf-8")
    update_readme(body)
    print(body)


if __name__ == "__main__":
    main()
