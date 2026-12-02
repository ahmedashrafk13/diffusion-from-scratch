"""MVTec AD splits and the mask-conditioned defect inpainting task.

Leakage-free protocol (fixed seed, stratified by defect type):
  dev      = all MVTec *train* good images + 50% of test-good + 50% of each defect type
  holdout  = the other 50% of test-good and of each defect type
The generator and every downstream model only ever see `dev`. `holdout` is touched once, for the
final downstream numbers.

Generator task: given a crop of an image with the defect region blanked out, plus the binary mask
and the (category, defect-type) label, predict the defect pixels. At synthesis time the context is
a *good* dev image, so each synthetic sample comes with an exact mask and box for free.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from .data import DATA

CATEGORIES = ["bottle", "hazelnut", "carpet"]
CROP = 128


@lru_cache(maxsize=None)
def load_category(cat: str) -> dict:
    d = np.load(DATA / "mvtec" / f"{cat}.npz")
    return {k: d[k] for k in d.files}


def defect_types(cat: str) -> list[str]:
    return sorted(set(load_category(cat)["defects"].tolist()) - {"good"})


def class_names(cat: str) -> list[str]:
    return ["good", *defect_types(cat)]


def generator_labels() -> list[tuple[str, str]]:
    """Global label space of the inpainting generator: every (category, defect type) pair."""
    return [(c, d) for c in CATEGORIES for d in defect_types(c)]


@lru_cache(maxsize=None)
def split(cat: str, seed: int = 0) -> dict[str, np.ndarray]:
    d = load_category(cat)
    rng = np.random.default_rng(seed)
    dev, hold = [np.flatnonzero(d["splits"] == "train")], []
    for name in ["good", *defect_types(cat)]:
        idx = np.flatnonzero((d["splits"] == "test") & (d["defects"] == name))
        idx = rng.permutation(idx)
        k = len(idx) // 2
        dev.append(idx[:k]); hold.append(idx[k:])
    return {"dev": np.sort(np.concatenate(dev)), "holdout": np.sort(np.concatenate(hold))}


def dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    """One of the 8 flips/rotations of the square (k in 0..7), applied to the last two dims."""
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, k % 4, dims=(-2, -1))


def crop_box(mask: np.ndarray, rng: np.random.Generator, jitter: int = 24) -> tuple[int, int, int]:
    """(top, left, scale): a CROP-sized window around the mask, or the whole image at scale 2 when the
    defect is too large for one window."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return int(rng.integers(0, h - CROP + 1)), int(rng.integers(0, w - CROP + 1)), 1
    if np.ptp(ys) > CROP - 16 or np.ptp(xs) > CROP - 16:
        return 0, 0, h // CROP
    cy = (ys.min() + ys.max()) // 2 + int(rng.integers(-jitter, jitter + 1))
    cx = (xs.min() + xs.max()) // 2 + int(rng.integers(-jitter, jitter + 1))
    top = int(np.clip(cy - CROP // 2, 0, h - CROP))
    left = int(np.clip(cx - CROP // 2, 0, w - CROP))
    return top, left, 1


def dilate(m: torch.Tensor, px: int) -> torch.Tensor:
    return F.max_pool2d(m, 2 * px + 1, stride=1, padding=px) if px > 0 else m


def take_window(img: torch.Tensor, top: int, left: int, scale: int) -> torch.Tensor:
    """img (..., 256, 256) -> (..., CROP, CROP)."""
    if scale > 1:
        return F.interpolate(img, size=(CROP, CROP), mode="area")
    return img[..., top:top + CROP, left:left + CROP]


@dataclass
class InpaintSample:
    x0: torch.Tensor      # (3, CROP, CROP) target, in [-1, 1]
    mask: torch.Tensor    # (1, CROP, CROP) region to generate
    label: int


class InpaintSource:
    """Random batches for training the defect inpainting generator, from dev defects only."""

    def __init__(self, device: str, seed: int = 0):
        self.device = device
        self.rng = np.random.default_rng(seed)
        labels = generator_labels()
        self.items = []  # (images uint8 256x256x3, mask, label)
        for cat in CATEGORIES:
            d = load_category(cat)
            for i in split(cat)["dev"]:
                if d["defects"][i] != "good":
                    self.items.append((d["images"][i], d["masks"][i], labels.index((cat, str(d["defects"][i])))))
        self.num_classes = len(labels)

    def batch(self, bs: int) -> dict:
        xs, ms, ys = [], [], []
        for j in self.rng.integers(0, len(self.items), bs):
            img, mask, y = self.items[j]
            k = int(self.rng.integers(0, 8))
            img_t = dihedral(torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1, k)
            m_t = dihedral(torch.from_numpy(mask)[None].float(), k)
            top, left, scale = crop_box(m_t[0].numpy() > 0, self.rng)
            xs.append(take_window(img_t[None], top, left, scale)[0])
            ms.append((take_window(m_t[None], top, left, scale)[0] > 0).float())
            ys.append(y)
        x0 = torch.stack(xs).to(self.device)
        mask = dilate(torch.stack(ms).to(self.device), 3)  # cover the defect's anti-aliased rim
        cond = torch.cat([mask, x0 * (1 - mask)], dim=1)
        return {"x0": x0, "y": torch.tensor(ys, device=self.device), "cond": cond, "weight": 1 + 4 * mask}
