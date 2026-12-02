"""Generation metrics.

FID  - Frechet distance between Gaussians fitted to InceptionV3 pool3 features (pytorch-fid weights,
       the same network as the TF reference implementation):
           ||mu_r - mu_g||^2 + Tr(S_r + S_g - 2 (S_r S_g)^{1/2})
KID  - unbiased MMD^2 with the cubic polynomial kernel k(x,y) = (x.y/d + 1)^3, averaged over subsets.
       Unbiased at small n, so it is the fairer number when only a few thousand samples are drawn.
CLIP - 100 * max(cos(E_img, E_text), 0) with OpenCLIP ViT-B/32 (Hessel et al., 2021).

FID is biased upward at small n: numbers here are FID-n with n stated, comparable only at equal n.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_INCEPTION = None
_CLIP = None


def _inception(device):
    global _INCEPTION
    if _INCEPTION is None:
        from pytorch_fid.inception import InceptionV3
        _INCEPTION = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().to(device)
    return _INCEPTION


@torch.no_grad()
def inception_features(images_uint8: np.ndarray, device: str = "cuda", batch: int = 200) -> np.ndarray:
    """uint8 NHWC -> (N, 2048) float64 features. Inputs are resized to 299 inside pytorch-fid."""
    net = _inception(device)
    feats = []
    for i in range(0, len(images_uint8), batch):
        x = torch.from_numpy(np.ascontiguousarray(images_uint8[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 255.0
        feats.append(net(x)[0].squeeze(-1).squeeze(-1).double().cpu())
    return torch.cat(feats).numpy()


def frechet_distance(f1: np.ndarray, f2: np.ndarray) -> float:
    """||mu1 - mu2||^2 + Tr(S1) + Tr(S2) - 2 Tr((S1 S2)^{1/2}).

    S1 S2 is a product of PSD matrices, so its eigenvalues are real and >= 0 and Tr((S1 S2)^{1/2}) is the sum
    of their square roots. That avoids scipy.linalg.sqrtm (whose signature changed across SciPy versions)."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    ev = np.linalg.eigvals(s1 @ s2)
    tr_covmean = np.sqrt(np.clip(ev.real, 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)


def kernel_inception_distance(f1: np.ndarray, f2: np.ndarray, subsets: int = 50, subset_size: int = 1000,
                              seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    d = f1.shape[1]
    m = min(subset_size, len(f1), len(f2))
    vals = []
    for _ in range(subsets):
        x = f1[rng.choice(len(f1), m, replace=False)]
        y = f2[rng.choice(len(f2), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        mmd = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
               - 2 * kxy.mean())
        vals.append(mmd)
    return float(np.mean(vals)), float(np.std(vals))


def _clip(device):
    global _CLIP
    if _CLIP is None:
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        _CLIP = (model.eval().to(device), open_clip.get_tokenizer("ViT-B-32"))
    return _CLIP


@torch.no_grad()
def clip_score(images_uint8: np.ndarray, prompts: list[str], device: str = "cuda", batch: int = 100) -> float:
    model, tok = _clip(device)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)[:, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)[:, None, None]
    scores = []
    for i in range(0, len(images_uint8), batch):
        x = torch.from_numpy(np.ascontiguousarray(images_uint8[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = (F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1) - mean) / std
        ie = F.normalize(model.encode_image(x).float(), dim=-1)
        te = F.normalize(model.encode_text(tok(prompts[i:i + batch]).to(device)).float(), dim=-1)
        scores.append((100 * (ie * te).sum(-1).clamp_min(0)).cpu())
    return float(torch.cat(scores).mean())


def feature_stats_cache(path, images_uint8: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Real-data features are expensive and reused across every experiment - cache them."""
    from pathlib import Path
    path = Path(path)
    if path.exists():
        return np.load(path)
    f = inception_features(images_uint8, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, f)
    return f
