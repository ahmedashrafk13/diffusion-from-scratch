"""Synthetic defect engine: paint generated defects into *good* dev images inside real dev defect masks.

Every synthetic sample carries its label, its exact mask and therefore its bounding boxes, so the
same pool feeds both the classifier and the detector. A cut-paste baseline (copy a real dev defect
patch onto a good image with the same transformed mask) is generated the same way, so the diffusion
data is compared against the cheap augmentation, not just against nothing.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .mvtec import CROP, crop_box, defect_types, dihedral, dilate, generator_labels, load_category, split
from .samplers import ddim_sample, make_denoiser


def _plan(cat: str, n: int, rng: np.random.Generator):
    """Choose (good image, donor defect image) pairs; defect types follow the dev distribution."""
    d = load_category(cat)
    dev = split(cat)["dev"]
    goods = [i for i in dev if d["defects"][i] == "good"]
    donors = [i for i in dev if d["defects"][i] != "good"]
    return [(int(rng.choice(goods)), int(rng.choice(donors)), int(rng.integers(0, 8)), int(rng.integers(0, 8)))
            for _ in range(n)]


def _to_t(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1


@torch.no_grad()
def synthesize(cat: str, n: int, model=None, diff=None, method: str = "diffusion", seed: int = 0, batch: int = 16,
               steps: int = 50, guidance: float = 2.0, device: str = "cuda"):
    """Returns dict(images uint8 (n,256,256,3), masks uint8 (n,256,256), defects (n,) str)."""
    d = load_category(cat)
    labels = generator_labels()
    rng = np.random.default_rng(seed)
    plan = _plan(cat, n, rng)
    out_img, out_mask, out_def = [], [], []
    for b0 in range(0, n, batch):
        chunk = plan[b0:b0 + batch]
        goods, masks, donors, wins, ys = [], [], [], [], []
        for gi, di, kg, km in chunk:
            good = dihedral(_to_t(d["images"][gi]), kg)
            m = dihedral(torch.from_numpy(d["masks"][di])[None].float(), km)
            donor = dihedral(_to_t(d["images"][di]), km)
            goods.append(good); masks.append(m); donors.append(donor)
            wins.append(crop_box(m[0].numpy() > 0, rng, jitter=16))
            ys.append(labels.index((cat, str(d["defects"][di]))))
            out_def.append(str(d["defects"][di]))
        good = torch.stack(goods).to(device)
        m = torch.stack(masks).to(device)
        region = dilate(m, 3)  # same 3px dilation the generator was trained with

        if method == "cutpaste":
            gen_full = torch.stack(donors).to(device)
        elif method == "sd":
            # SD 1.5 + MVTec LoRA + inpaint ControlNet, repainting the same dilated region (profile resolution)
            from PIL import Image
            from .sd import DEFAULT_LORA, generate
            from .data import to_uint8
            from .profile import P
            outs = []
            for i in range(len(chunk)):
                img = Image.fromarray(to_uint8(good[i:i + 1])[0])
                msk = Image.fromarray((region[i, 0].cpu().numpy() * 255).astype(np.uint8))
                o = generate("mask", f"a photo of a {cat} with sks {out_def[b0 + i]} defect", img, msk, size=P["sd_res"],
                             steps=P["sd_steps"], guidance=6.0, seed=seed * 100003 + b0 + i, lora=DEFAULT_LORA,
                             base=P["sd_base"])
                outs.append(torch.from_numpy(np.asarray(o.resize(img.size, Image.BICUBIC))).permute(2, 0, 1).float() / 127.5 - 1)
            gen_full = torch.stack(outs).to(device)
        elif method == "diffusion":
            def window(x, w):
                top, left, s = w
                return F.interpolate(x, size=(CROP, CROP), mode="area") if s > 1 else x[..., top:top + CROP, left:left + CROP]
            ctx = torch.cat([window(good[i:i + 1], w) for i, w in enumerate(wins)])
            reg = (torch.cat([window(region[i:i + 1], w) for i, w in enumerate(wins)]) > 0).float()
            cond = torch.cat([reg, ctx * (1 - reg)], dim=1)
            den = make_denoiser(model, torch.tensor(ys, device=device), guidance=guidance, cond=cond)
            g = torch.Generator(device).manual_seed(seed * 100003 + b0)
            x = ddim_sample(diff, den, ctx.shape, device, steps=steps, generator=g, known=(ctx, 1 - reg))
            gen_full = good.clone()
            for i, (top, left, s) in enumerate(wins):
                if s > 1:
                    gen_full[i] = F.interpolate(x[i:i + 1], size=good.shape[-2:], mode="bilinear", align_corners=False)[0]
                else:
                    gen_full[i, :, top:top + CROP, left:left + CROP] = x[i]
        else:
            raise ValueError(method)

        comp = good * (1 - region) + gen_full * region
        out_img.append(((comp.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        out_mask.append((m[:, 0] > 0).byte().cpu().numpy())
    return {"images": np.concatenate(out_img), "masks": np.concatenate(out_mask), "defects": np.array(out_def)}


def boxes_from_mask(mask: np.ndarray, min_area: int = 4) -> np.ndarray:
    """Connected components of a binary mask -> (k, 4) xyxy boxes."""
    import cv2
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = [(x, y, x + w, y + h) for x, y, w, h, a in stats[1:] if a >= min_area]
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


__all__ = ["synthesize", "boxes_from_mask", "defect_types"]
