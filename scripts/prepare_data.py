"""Download datasets from Hugging Face mirrors and convert them to compact numpy arrays.

    python scripts/prepare_data.py cifar10 celeba mvtec

Mirrors (official hosts are slow or dead from this machine):
  CIFAR-10   uoft-cs/cifar10
  CelebA     nielsr/CelebA-faces              (202,599 aligned 178x218 faces -> 140px centre crop -> 64x64)
  MVTec AD   TheoM55/mvtec_all_objects_split  (images + ground-truth masks -> 256x256)

NOTE: pyarrow is imported before torch on purpose - the reverse order segfaults on this Windows box.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pyarrow.parquet as pq  # noqa: I001  (must precede any torch import)
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

DATA = Path(__file__).resolve().parents[1] / "data"
MVTEC_CATEGORIES = ["bottle", "hazelnut", "carpet"]
MVTEC_RES = 256


def _img(cell) -> Image.Image:
    return Image.open(io.BytesIO(cell["bytes"]))


def cifar10():
    out = DATA / "cifar10.npz"
    if out.exists():
        return print(f"{out} exists")
    arrays = {}
    for split in ["train", "test"]:
        t = pq.read_table(hf_hub_download("uoft-cs/cifar10", f"plain_text/{split}-00000-of-00001.parquet", repo_type="dataset"))
        arrays[f"x_{split}"] = np.stack([np.asarray(_img(c).convert("RGB")) for c in tqdm(t.column("img").to_pylist(), desc=split)])
        arrays[f"y_{split}"] = np.asarray(t.column("label").to_pylist(), dtype=np.int64)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out)
    print({k: v.shape for k, v in arrays.items()})


def _celeba_batch(blobs: list[bytes]) -> np.ndarray:
    """Decode + 140x140 centre crop (the standard CelebA-64 protocol) + bicubic resize to 64x64."""
    out = []
    for b in blobs:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        w, h = im.size
        cx, cy, s = w // 2, h // 2, 70
        out.append(np.asarray(im.crop((cx - s, cy - s, cx + s, cy + s)).resize((64, 64), Image.BICUBIC)))
    return np.stack(out)


def celeba():
    out = DATA / "celeba64.npy"
    if out.exists():
        return print(f"{out} exists")
    import os
    from concurrent.futures import ProcessPoolExecutor
    chunks = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2))) as ex:
        for i in range(3):
            f = hf_hub_download("nielsr/CelebA-faces", f"data/train-0000{i}-of-00003.parquet", repo_type="dataset")
            pf = pq.ParquetFile(f)
            batches = ([c["bytes"] for c in rb.column(0).to_pylist()] for rb in pf.iter_batches(batch_size=1024, columns=["image"]))
            for arr in tqdm(ex.map(_celeba_batch, batches), desc=f"shard {i}", total=pf.metadata.num_rows // 1024 + 1):
                chunks.append(arr)
    arr = np.concatenate(chunks)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(out)
    print(arr.shape)


def mvtec():
    from huggingface_hub import HfApi
    repo = "TheoM55/mvtec_all_objects_split"
    files = [s.rfilename for s in HfApi().dataset_info(repo).siblings]
    root = DATA / "mvtec"
    root.mkdir(parents=True, exist_ok=True)
    for cat in MVTEC_CATEGORIES:
        out = root / f"{cat}.npz"
        if out.exists():
            print(f"{out} exists")
            continue
        imgs, masks, defects, splits = [], [], [], []
        shards = sorted(f for f in files if f.startswith(f"data/{cat}.") and f.endswith(".parquet"))
        for shard in shards:
            split = shard.split(".")[1].split("-")[0]
            t = pq.read_table(hf_hub_download(repo, shard, repo_type="dataset"))
            for r in tqdm(t.to_pylist(), desc=shard):
                im = _img(r["image_path"]).convert("RGB").resize((MVTEC_RES, MVTEC_RES), Image.BICUBIC)
                if r["label"] == 1 and r["mask_path"] and r["mask_path"].get("bytes"):
                    m = _img(r["mask_path"]).convert("L").resize((MVTEC_RES, MVTEC_RES), Image.NEAREST)
                    m = (np.asarray(m) > 127).astype(np.uint8)
                else:
                    m = np.zeros((MVTEC_RES, MVTEC_RES), np.uint8)
                imgs.append(np.asarray(im)); masks.append(m)
                defects.append("good" if r["label"] == 0 else r["defect"]); splits.append(split)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, images=np.stack(imgs), masks=np.stack(masks), defects=np.array(defects), splits=np.array(splits))
        tmp.replace(out)
        u, c = np.unique(np.array(defects), return_counts=True)
        print(cat, dict(zip(u, c)))


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ["cifar10", "celeba", "mvtec"]:
        globals()[name]()
