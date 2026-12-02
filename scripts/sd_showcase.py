"""Stable Diffusion stage figure: ControlNet conditioning from edge, pose and mask inputs, and the MVTec LoRA
against the base model on identical seeds.

    python scripts/sd_showcase.py            # -> results/figures/sd_controlnet.png, sd_lora_vs_base.png

Rows of sd_controlnet.png
  edge  - Canny edges of a real MVTec image; two prompts re-skin the same structure
  pose  - a rendered OpenPose skeleton (drawn here with the standard 18-keypoint colour code); three prompts
  mask  - inpaint ControlNet + the DreamBooth-style LoRA painting a named defect into a good image
sd_lora_vs_base.png: same good image, mask, prompt and seed, with and without the LoRA, for every category.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image, ImageDraw

from dfs import profile
from dfs.mvtec import CATEGORIES, load_category, split
from dfs.sd import DEFAULT_LORA, canny, generate

P = profile.P
SIZE = P["sd_res"]
CELL = 256  # display size of every tile in the figures

# OpenPose COCO-18 keypoints: nose, neck, r-shoulder, r-elbow, r-wrist, l-shoulder, l-elbow, l-wrist, r-hip, r-knee,
# r-ankle, l-hip, l-knee, l-ankle, r-eye, l-eye, r-ear, l-ear. Limb pairs and colours follow the OpenPose renderer.
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
         (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
          (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
          (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
# a person standing, one arm raised (normalised x, y)
POSE = [(0.50, 0.16), (0.50, 0.27), (0.40, 0.27), (0.33, 0.17), (0.30, 0.06), (0.60, 0.27), (0.66, 0.40),
        (0.68, 0.52), (0.44, 0.55), (0.43, 0.72), (0.42, 0.90), (0.56, 0.55), (0.58, 0.72), (0.60, 0.90),
        (0.48, 0.14), (0.52, 0.14), (0.45, 0.15), (0.55, 0.15)]


def skeleton(size: int) -> Image.Image:
    canvas = np.zeros((size, size, 3), np.uint8)
    pts = [(x * size, y * size) for x, y in POSE]
    stick = max(2, size // 128)
    for k, (a, b) in enumerate(LIMBS):
        (xa, ya), (xb, yb) = pts[a], pts[b]
        mx, my = (xa + xb) / 2, (ya + yb) / 2
        length = ((xa - xb) ** 2 + (ya - yb) ** 2) ** 0.5
        angle = np.degrees(np.arctan2(ya - yb, xa - xb))
        poly = cv2.ellipse2Poly((int(mx), int(my)), (int(length / 2), stick), int(angle), 0, 360, 1)
        cv2.fillConvexPoly(canvas, poly, [int(c * 0.6) for c in COLORS[k]])
    for k, (x, y) in enumerate(pts):
        cv2.circle(canvas, (int(x), int(y)), max(2, size // 128), COLORS[k], thickness=-1)
    return Image.fromarray(canvas)


def tile(img: Image.Image, label: str) -> Image.Image:
    img = img.convert("RGB").resize((CELL, CELL), Image.BICUBIC)
    out = Image.new("RGB", (CELL, CELL + 22), "white")
    out.paste(img, (0, 22))
    ImageDraw.Draw(out).text((4, 4), label[:40], fill="black")
    return out


def sheet(rows: list[list[Image.Image]], path: Path):
    w = max(len(r) for r in rows)
    canvas = Image.new("RGB", (w * (CELL + 4), len(rows) * (CELL + 26)), "white")
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            canvas.paste(t, (j * (CELL + 4), i * (CELL + 26)))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    print("wrote", path, flush=True)


def defect_case(cat: str, seed: int = 0):
    """A good dev image plus a real dev defect mask (and its defect name) to paint into it."""
    d = load_category(cat)
    dev = split(cat)["dev"]
    rng = np.random.default_rng(seed)
    good = int(rng.choice([i for i in dev if d["defects"][i] == "good"]))
    donor = int(rng.choice([i for i in dev if d["defects"][i] != "good"]))
    mask = cv2.dilate(d["masks"][donor] * 255, np.ones((7, 7), np.uint8))
    return Image.fromarray(d["images"][good]), Image.fromarray(mask), str(d["defects"][donor])


def overlay(img: Image.Image, mask: Image.Image) -> Image.Image:
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    m = np.asarray(mask.convert("L").resize(img.size)) > 127
    a[m] = 0.5 * a[m] + [127, 0, 0]
    return Image.fromarray(a.astype(np.uint8))


def main():
    base = P["sd_base"]
    lora = DEFAULT_LORA if (DEFAULT_LORA / "pytorch_lora_weights.safetensors").exists() else None
    kw = dict(size=SIZE, steps=P["sd_steps"], base=base)
    rows = []

    # edge: structure of a real bottle, two different materials
    src = Image.fromarray(load_category("bottle")["images"][0])
    edge_prompts = ["a top view of a green glass bottle on a wooden table, studio photo",
                    "a top view of a ceramic bowl, product photo"]
    outs = [generate("edge", p, src, seed=1, guidance=7.5, **kw) for p in edge_prompts]
    rows.append([tile(src, "input (MVTec bottle)"), tile(canny(src.resize((SIZE, SIZE))), "edge map (Canny)"),
                 *[tile(o, p.split(",")[0].replace("a top view of ", "")) for o, p in zip(outs, edge_prompts)]])

    # pose: one skeleton, three prompts
    sk = skeleton(SIZE)
    pose_prompts = ["a photo of an astronaut on the moon", "a photo of a dancer in a studio",
                    "an oil painting of a knight in armour"]
    outs = [generate("pose", p, sk, seed=2, guidance=7.5, **kw) for p in pose_prompts]
    rows.append([tile(sk, "pose input (OpenPose)"), *[tile(o, p.replace("a photo of ", "")) for o, p in zip(outs, pose_prompts)]])

    # mask: base SD vs SD + MVTec LoRA, same seed, every category
    cases = {cat: defect_case(cat) for cat in CATEGORIES}
    # the base model gets the plain-English defect name (it cannot know the rare token); the LoRA gets "sks <name>"
    base_out = {cat: generate("mask", f"a photo of a {cat} with a {dname.replace('_', ' ')} defect", g, m, seed=3,
                              guidance=6.0, **kw)
                for cat, (g, m, dname) in cases.items()}
    lora_out = {cat: generate("mask", f"a photo of a {cat} with sks {dname} defect", g, m, seed=3, guidance=6.0, lora=lora, **kw)
                for cat, (g, m, dname) in cases.items()} if lora else {}
    cat0 = CATEGORIES[0]
    g, m, dname = cases[cat0]
    rows.append([tile(g, f"good {cat0}"), tile(overlay(g, m), f"mask ({dname})"),
                 tile(base_out[cat0], "inpaint CN, base SD"),
                 tile(lora_out.get(cat0, base_out[cat0]), "inpaint CN + LoRA" if lora else "(no LoRA trained)")])
    sheet(rows, profile.FIGURES / "sd_controlnet.png")

    lrows = []
    for cat, (g, m, dname) in cases.items():
        lrows.append([tile(g, f"good {cat}"), tile(overlay(g, m), f"mask: {dname}"), tile(base_out[cat], "base SD 1.5, plain prompt"),
                      tile(lora_out.get(cat, base_out[cat]), "SD 1.5 + MVTec LoRA" if lora else "(no LoRA trained)")])
    sheet(lrows, profile.FIGURES / "sd_lora_vs_base.png")


if __name__ == "__main__":
    main()
