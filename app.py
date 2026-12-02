"""Gradio demo.

  1. From-scratch U-Net   - pick a trained model, class, sampler (DDPM / DDIM), steps, eta, guidance scale
  2. Defect engine        - paint a synthetic MVTec defect into a good image (diffusion vs cut-paste)
  3. SD + ControlNet      - prompt + control image (edge / pose / mask) in, generated image out; optional MVTec LoRA

    python app.py            # http://127.0.0.1:7860
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import gradio as gr
import numpy as np
import torch
from PIL import Image

from dfs.data import CIFAR10_CLASSES
from dfs.samplers import ddim_sample, ddpm_sample, make_denoiser

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {p.parent.name: p for p in sorted((ROOT / "runs").glob("*/last.pt")) if p.parent.name not in ("smoke", "mvtec_inpaint")}


@lru_cache(maxsize=3)
def _load(name):
    from dfs.trainer import load_model
    return load_model(MODELS[name], DEV)


def to_pil_grid(x: torch.Tensor, nrow: int) -> Image.Image:
    from torchvision.utils import make_grid
    g = make_grid((x.clamp(-1, 1) + 1) / 2, nrow=nrow, padding=2)
    return Image.fromarray((g.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).resize(
        (g.shape[2] * 3, g.shape[1] * 3), Image.NEAREST)


def sample_scratch(name, cls, sampler, steps, eta, guidance, seed, n):
    if not name:
        raise gr.Error("No trained model found in runs/ - train one with scripts/train.py first")
    model, diff, meta = _load(name)
    n = int(n)
    y = None
    if model.cfg.num_classes:
        y = torch.full((n,), CIFAR10_CLASSES.index(cls), device=DEV) if cls != "(one of each)" else torch.arange(n, device=DEV) % 10
    den = make_denoiser(model, y, guidance=guidance if y is not None else 1.0)
    g = torch.Generator(DEV).manual_seed(int(seed))
    shape = (n, 3, model.cfg.image_size, model.cfg.image_size)
    with torch.no_grad():
        x = ddpm_sample(diff, den, shape, DEV, generator=g) if sampler == "DDPM (1000 steps)" else \
            ddim_sample(diff, den, shape, DEV, steps=int(steps), eta=eta, generator=g)
    return to_pil_grid(x, nrow=min(n, 8)), f"{name} | step {meta['step']} | schedule {meta['schedule']}"


# ---------------------------------------------------------------- defect engine
@lru_cache(maxsize=1)
def _generator():
    from dfs.trainer import load_model
    return load_model(ROOT / "runs" / "mvtec_inpaint" / "last.pt", DEV)


def defect_demo(cat, seed, guidance):
    from dfs.synth import synthesize
    p = ROOT / "runs" / "mvtec_inpaint" / "last.pt"
    if not p.exists():
        raise gr.Error("Defect generator not trained yet - run scripts/train_inpaint.py")
    model, diff, _ = _generator()
    a = synthesize(cat, 4, model, diff, method="diffusion", seed=int(seed), guidance=guidance, device=DEV)
    b = synthesize(cat, 4, method="cutpaste", seed=int(seed), device=DEV)
    overlay = []
    for img, m in zip(a["images"], a["masks"]):
        o = img.copy()
        o[m > 0] = (0.5 * o[m > 0] + [127, 0, 0]).astype(np.uint8)
        overlay.append(o)
    row = lambda xs: Image.fromarray(np.concatenate(list(xs), 1))
    return row(a["images"]), row(overlay), row(b["images"]), ", ".join(a["defects"])


# ---------------------------------------------------------------- SD + ControlNet
def sd_demo(prompt, control_img, mask_img, kind, use_lora, steps, guidance, cscale, seed):
    from dfs.sd import DEFAULT_LORA, generate, make_control
    if control_img is None:
        raise gr.Error("Upload a control image")
    image = Image.fromarray(control_img)
    mask = None
    if kind == "mask":
        if mask_img is None:
            raise gr.Error("Mask mode needs a mask (white = repaint)")
        mask = Image.fromarray(mask_img)
    lora = DEFAULT_LORA if use_lora and (DEFAULT_LORA / "pytorch_lora_weights.safetensors").exists() else None
    out = generate(kind, prompt, image, mask, steps=int(steps), guidance=guidance, control_scale=cscale, seed=int(seed), lora=lora)
    ctrl = make_control(kind, image.resize((512, 512)), mask) if kind != "mask" else None
    return out, ctrl


with gr.Blocks(title="Diffusion from scratch") as demo:
    gr.Markdown("# Diffusion from scratch\nConvolutional U-Net + DDPM/DDIM + classifier-free guidance, a synthetic "
                "defect engine for MVTec AD, and a Stable Diffusion LoRA/ControlNet stage.")
    with gr.Tab("From-scratch U-Net"):
        with gr.Row():
            with gr.Column():
                m = gr.Dropdown(list(MODELS), value=next(iter(MODELS), None), label="Model")
                c = gr.Dropdown(["(one of each)", *CIFAR10_CLASSES], value="(one of each)", label="Class (CIFAR-10 models)")
                s = gr.Radio(["DDIM", "DDPM (1000 steps)"], value="DDIM", label="Sampler")
                st = gr.Slider(10, 250, 50, step=5, label="DDIM steps")
                eta = gr.Slider(0, 1, 0, step=0.1, label="DDIM eta (0 = deterministic)")
                w = gr.Slider(0, 8, 2, step=0.5, label="Guidance scale w (0 = unconditional, 1 = no guidance)")
                seed = gr.Number(0, label="Seed", precision=0)
                n = gr.Slider(1, 64, 16, step=1, label="Images")
                go = gr.Button("Sample", variant="primary")
            with gr.Column():
                out = gr.Image(label="Samples")
                info = gr.Textbox(label="Model info")
        go.click(sample_scratch, [m, c, s, st, eta, w, seed, n], [out, info])
    with gr.Tab("Defect engine (MVTec AD)"):
        with gr.Row():
            cat = gr.Dropdown(["bottle", "hazelnut", "carpet"], value="bottle", label="Category")
            dseed = gr.Number(0, label="Seed", precision=0)
            dw = gr.Slider(0, 5, 2, step=0.5, label="Guidance scale")
            dgo = gr.Button("Synthesize", variant="primary")
        o1 = gr.Image(label="Diffusion-synthesised defects")
        o2 = gr.Image(label="Generated region (red overlay = mask, gives free box labels)")
        o3 = gr.Image(label="Cut-paste baseline (same plan)")
        dtxt = gr.Textbox(label="Defect types")
        dgo.click(defect_demo, [cat, dseed, dw], [o1, o2, o3, dtxt])
    with gr.Tab("Stable Diffusion + ControlNet"):
        with gr.Row():
            with gr.Column():
                pr = gr.Textbox("a photo of a bottle with sks contamination defect", label="Prompt")
                ci = gr.Image(label="Control image (photo for edge/mask; skeleton or photo for pose)")
                mi = gr.Image(label="Mask (mask mode only; white = repaint)", image_mode="L")
                kind = gr.Radio(["edge", "pose", "mask"], value="edge", label="Control")
                lo = gr.Checkbox(True, label="Use MVTec LoRA (if trained)")
                sst = gr.Slider(10, 50, 25, step=1, label="Steps")
                sg = gr.Slider(1, 12, 7.5, step=0.5, label="Guidance scale")
                cs = gr.Slider(0, 2, 1, step=0.1, label="ControlNet scale")
                ss = gr.Number(0, label="Seed", precision=0)
                sgo = gr.Button("Generate", variant="primary")
            with gr.Column():
                so = gr.Image(label="Generated")
                sc = gr.Image(label="Control map used")
        sgo.click(sd_demo, [pr, ci, mi, kind, lo, sst, sg, cs, ss], [so, sc])

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
