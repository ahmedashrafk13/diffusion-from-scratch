"""DreamBooth-style LoRA fine-tune of Stable Diffusion 1.5 on MVTec dev defects (diffusers + peft).

Instance prompts bind a rare token to each defect: "a photo of a bottle with sks broken_large defect".
Good dev images are trained alongside with the plain class prompt ("a photo of a bottle"), which plays the
role of DreamBooth's prior-preservation set without generating class images first.

Memory plan for 4 GB: latents and text embeddings are computed once and cached, VAE and text encoder
are then freed; only the fp16 UNet (frozen) + fp32 LoRA weights are on the GPU, with gradient checkpointing.

    python scripts/sd_lora.py --steps 1200 --res 384
    python scripts/sd_lora.py --base hf-internal-testing/tiny-stable-diffusion-pipe --steps 5 --res 64  # smoke test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dfs import profile
from dfs.mvtec import CATEGORIES, load_category, split
from dfs.sd import DEFAULT_LORA


def prompt_for(cat: str, defect: str) -> str:
    return f"a photo of a {cat.replace('_', ' ')}" if defect == "good" else f"a photo of a {cat} with sks {defect} defect"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=profile.P["sd_base"])
    ap.add_argument("--cats", nargs="+", default=CATEGORIES)
    ap.add_argument("--steps", type=int, default=profile.P["sd_lora_steps"])
    ap.add_argument("--res", type=int, default=profile.P["sd_res"])
    ap.add_argument("--batch-size", type=int, default=profile.P["sd_lora_bs"])
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--good-per-cat", type=int, default=40)
    ap.add_argument("--out", default=str(DEFAULT_LORA))
    args = ap.parse_args()

    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.training_utils import cast_training_params
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTokenizer

    dev = "cuda"
    tiny = "hf-internal-testing" in args.base
    dtype = torch.float16
    variant = None if tiny else "fp16"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    # ---- dataset: dev defects (+ a sample of dev goods) ----
    items = []
    for cat in args.cats:
        d = load_category(cat)
        dev_idx = split(cat)["dev"]
        defects = [i for i in dev_idx if d["defects"][i] != "good"]
        goods = rng.choice([i for i in dev_idx if d["defects"][i] == "good"], args.good_per_cat, replace=False)
        for i in [*defects, *goods]:
            items.append((d["images"][i], prompt_for(cat, str(d["defects"][i]))))
    print(f"{len(items)} training images", flush=True)

    # ---- cache text embeddings and VAE latents (8 dihedral views each), then free both encoders ----
    tok = CLIPTokenizer.from_pretrained(args.base, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(args.base, subfolder="text_encoder", torch_dtype=dtype, variant=variant).to(dev)
    prompts = sorted({p for _, p in items})
    with torch.no_grad():
        ids = tok(prompts, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids
        emb = {p: e for p, e in zip(prompts, te(ids.to(dev))[0].cpu())}
    del te
    vae = AutoencoderKL.from_pretrained(args.base, subfolder="vae", torch_dtype=torch.float32).to(dev)
    sf = vae.config.scaling_factor
    lat = []
    with torch.no_grad():
        for img, p in items:
            x = torch.from_numpy(np.asarray(Image.fromarray(img).resize((args.res, args.res), Image.BICUBIC))).permute(2, 0, 1)
            x = x.float().div(127.5).sub(1)[None].to(dev)
            views = torch.cat([torch.rot90(x, k, (-2, -1)) for k in range(4)] + [torch.rot90(x.flip(-1), k, (-2, -1)) for k in range(4)])
            lat.append((vae.encode(views).latent_dist.sample() * sf).half().cpu())
    del vae
    torch.cuda.empty_cache()
    E = torch.stack([emb[p] for _, p in items])
    L = torch.stack(lat)  # (N, 8, 4, h, w)

    # ---- UNet + LoRA ----
    unet = UNet2DConditionModel.from_pretrained(args.base, subfolder="unet", torch_dtype=dtype, variant=variant).to(dev)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    cast_training_params(unet, dtype=torch.float32)
    unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    print(f"LoRA params: {sum(p.numel() for p in params) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    noise_sched = DDPMScheduler.from_pretrained(args.base, subfolder="scheduler")
    scaler = torch.amp.GradScaler("cuda")
    bs = args.batch_size
    unet.train()
    for step in range(1, args.steps + 1):
        i = torch.from_numpy(rng.integers(0, len(items), bs))
        v = torch.from_numpy(rng.integers(0, 8, bs))
        z0 = L[i, v].to(dev).float()
        noise = torch.randn_like(z0)
        t = torch.randint(0, noise_sched.config.num_train_timesteps, (bs,), device=dev)
        zt = noise_sched.add_noise(z0, noise, t)
        with torch.autocast("cuda", dtype=dtype):
            pred = unet(zt, t, E[i].to(dev)).sample
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()
        if step % 50 == 0 or step == args.steps:
            print(f"step {step} loss {loss.item():.4f} mem {torch.cuda.max_memory_allocated() / 1e9:.2f}GB", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    unet = unet.to(torch.float32)
    StableDiffusionPipeline.save_lora_weights(out, unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
                                              safe_serialization=True)
    (out / "train_args.txt").write_text(repr(vars(args)))
    print(f"saved LoRA to {out}")


if __name__ == "__main__":
    main()
