"""Image sources for diffusion training.

Everything is held as uint8 (N, H, W, 3) arrays and batched by index, which avoids DataLoader
worker start-up cost on Windows and keeps a 32-64 px training loop GPU-bound.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def load_cifar10(train: bool = True) -> tuple[np.ndarray, np.ndarray]:
    path = DATA / "cifar10.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/prepare_data.py cifar10` first")
    d = np.load(path)
    split = "train" if train else "test"
    return d[f"x_{split}"], d[f"y_{split}"]


def load_celeba64() -> tuple[np.ndarray, None]:
    path = DATA / "celeba64.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/prepare_data.py celeba` first")
    return np.load(path, mmap_mode="r"), None


class ArraySource:
    """Random-batch sampler over a uint8 image array with random horizontal flips."""

    def __init__(self, images: np.ndarray, labels: np.ndarray | None, device: str, on_gpu: bool | None = None):
        self.n = len(images)
        self.labels = None if labels is None else torch.as_tensor(labels, device=device)
        size_gb = images.nbytes / 1e9
        self.on_gpu = (size_gb < 0.8) if on_gpu is None else on_gpu
        t = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2)  # uint8 NCHW
        self.images = t.to(device) if self.on_gpu else t.pin_memory() if torch.cuda.is_available() else t
        self.device = device

    def batch(self, bs: int, generator: torch.Generator | None = None):
        idx = torch.randint(0, self.n, (bs,), generator=generator)
        x = self.images[idx.to(self.images.device)].to(self.device, non_blocking=True).float() / 127.5 - 1.0
        flip = torch.rand(bs, device=self.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        y = None if self.labels is None else self.labels[idx.to(self.labels.device)]
        return x, y


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[-1, 1] NCHW tensor -> uint8 NHWC array."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def save_grid(x: torch.Tensor, path: Path, nrow: int = 8) -> None:
    from torchvision.utils import save_image
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image((x.clamp(-1, 1) + 1) / 2, str(path), nrow=nrow, padding=2)
