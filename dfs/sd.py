"""Stable Diffusion + ControlNet stage (the only place diffusers is used).

Control modes
  edge  - Canny edges of the input image            (lllyasviel/control_v11p_sd15_canny)
  pose  - an OpenPose skeleton image; if a photo is given and controlnet_aux is installed the
          skeleton is extracted, otherwise the input is used as the skeleton  (control_v11p_sd15_openpose)
  mask  - inpaint ControlNet: masked pixels are set to -1 in the control image and repainted
          (control_v11p_sd15_inpaint); this is the SD path of the synthetic defect engine

fp16 weights; model CPU offload only on small GPUs (< 8 GB, e.g. a 4 GB GTX 1650), straight to GPU on a T4.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONTROLNETS = {
    "edge": "lllyasviel/control_v11p_sd15_canny",
    "pose": "lllyasviel/control_v11p_sd15_openpose",
    "mask": "lllyasviel/control_v11p_sd15_inpaint",
}
from .profile import RUNS

DEFAULT_LORA = RUNS / "sd_lora"


def canny(image: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    import cv2
    e = cv2.Canny(np.asarray(image.convert("RGB")), low, high)
    return Image.fromarray(np.stack([e] * 3, -1))


def pose_map(image: Image.Image) -> Image.Image:
    try:
        from controlnet_aux import OpenposeDetector
    except ImportError:
        return image.convert("RGB")  # treat the input as an already-rendered skeleton
    return OpenposeDetector.from_pretrained("lllyasviel/Annotators")(image)


def inpaint_control(image: Image.Image, mask: Image.Image) -> torch.Tensor:
    img = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    m = np.asarray(mask.convert("L").resize(image.size)) > 127
    img[m] = -1.0  # the inpaint ControlNet's "unknown pixel" convention
    return torch.from_numpy(img).permute(2, 0, 1)[None]


def make_control(kind: str, image: Image.Image, mask: Image.Image | None = None):
    if kind == "edge":
        return canny(image)
    if kind == "pose":
        return pose_map(image)
    if kind == "mask":
        if mask is None:
            raise ValueError("mask control needs a mask image")
        return inpaint_control(image, mask)
    raise ValueError(kind)


@lru_cache(maxsize=2)
def pipeline(kind: str, base: str = BASE, lora: str | None = None, offload: bool | None = None):
    from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline, StableDiffusionControlNetPipeline
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tiny = "hf-internal-testing" in base  # smoke-test pipeline: random ControlNet shaped like its UNet
    variant = "fp16" if dtype == torch.float16 and not tiny else None
    if tiny:
        from diffusers import UNet2DConditionModel
        # the tiny VAE downsamples 2x (SD: 8x), so the conditioning embedder gets a single stride-2 stage
        cn = ControlNetModel.from_unet(UNet2DConditionModel.from_pretrained(base, subfolder="unet"),
                                       conditioning_embedding_out_channels=(16, 32)).to(dtype)
    else:
        cn = ControlNetModel.from_pretrained(CONTROLNETS[kind], torch_dtype=dtype, variant=variant)
    from diffusers import UniPCMultistepScheduler
    cls = StableDiffusionControlNetInpaintPipeline if kind == "mask" else StableDiffusionControlNetPipeline
    # explicit scheduler: fast multistep solver, and sidesteps stale scheduler class names in some repos
    sched = UniPCMultistepScheduler.from_pretrained(base, subfolder="scheduler")
    if tiny:  # the tiny test repo's model_index.json names Flax classes; assemble it from its PyTorch parts instead
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
        pipe = cls(vae=AutoencoderKL.from_pretrained(base, subfolder="vae", torch_dtype=dtype),
                   text_encoder=CLIPTextModel.from_pretrained(base, subfolder="text_encoder", torch_dtype=dtype),
                   tokenizer=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer"),
                   unet=UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=dtype),
                   controlnet=cn, scheduler=sched, safety_checker=None, feature_extractor=None,
                   requires_safety_checker=False)
    else:
        pipe = cls.from_pretrained(base, controlnet=cn, scheduler=sched, torch_dtype=dtype, variant=variant,
                                   safety_checker=None, requires_safety_checker=False)
    if lora and Path(lora).exists():
        pipe.load_lora_weights(lora)
    if offload is None:
        offload = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 8e9
    if torch.cuda.is_available() and offload:
        pipe.enable_model_cpu_offload()
    elif torch.cuda.is_available():
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(kind: str, prompt: str, image: Image.Image, mask: Image.Image | None = None, *, size: int = 512,
             steps: int = 30, guidance: float = 7.5, control_scale: float = 1.0, seed: int = 0,
             negative: str = "blurry, low quality, cartoon", base: str = BASE, lora: str | None = None) -> Image.Image:
    image = image.convert("RGB").resize((size, size), Image.BICUBIC)
    pipe = pipeline(kind, base, str(lora) if lora else None)
    g = torch.Generator("cpu").manual_seed(seed)
    common = dict(prompt=prompt, negative_prompt=negative, num_inference_steps=steps, guidance_scale=guidance,
                  controlnet_conditioning_scale=control_scale, generator=g, height=size, width=size)
    if kind == "mask":
        mask = mask.convert("L").resize((size, size), Image.NEAREST)
        out = pipe(image=image, mask_image=mask, control_image=inpaint_control(image, mask), **common)
    else:
        out = pipe(image=make_control(kind, image), **common)
    return out.images[0]
