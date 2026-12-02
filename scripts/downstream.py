"""Does synthetic defect data help a real model? Train on dev (real + synthetic at a mix ratio), test on holdout.

    python scripts/downstream.py --task cls --seeds 0 1 2
    python scripts/downstream.py --task det --seeds 0 1

Arms
  real         real dev images only (the baseline)
  diff@r       + r x (number of real dev defects) diffusion-synthesised defects, r in {0.5, 1, 2, 4}
  cut@1        + 1x cut-paste defects (cheap-augmentation baseline the generator has to beat)
  diffonly@1   diffusion defects *replace* real defects (diagnostic: does the synthetic data carry signal?)
  sd@1         + 1x Stable Diffusion (LoRA + inpaint ControlNet) defects, same masks/plan (optional arm)

Controls: every arm runs the same number of optimiser steps with the same batch size, so "more data" never
means "more training". Holdout images are never seen by the generator or by any downstream model.
Results append to results/downstream_<task>.jsonl; finished (category, arm, seed) runs are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from dfs import profile
from dfs.mvtec import CATEGORIES, class_names, dihedral, load_category, split
from dfs.synth import boxes_from_mask

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["real", "diff@0.5", "diff@1", "diff@2", "diff@4", "cut@1", "diffonly@1"]
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def load_pool(cat: str, method: str) -> dict:
    p = profile.SYNTH / f"{cat}_{method}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run scripts/synthesize.py")
    d = np.load(p)
    return {k: d[k] for k in d.files}


def build_train_set(cat: str, arm: str, seed: int):
    """-> images uint8 (N,256,256,3), labels (N,), masks (N,256,256)"""
    d = load_category(cat)
    names = class_names(cat)
    dev = split(cat)["dev"]
    real_def = [i for i in dev if d["defects"][i] != "good"]
    goods = [i for i in dev if d["defects"][i] == "good"]
    kind, _, r = arm.partition("@")
    keep_real = kind != "diffonly"
    imgs = [d["images"][goods]]
    labels = [np.zeros(len(goods), np.int64)]
    masks = [d["masks"][goods]]
    if keep_real:
        imgs.append(d["images"][real_def]); masks.append(d["masks"][real_def])
        labels.append(np.array([names.index(str(x)) for x in d["defects"][real_def]]))
    if kind != "real":
        pool = load_pool(cat, {"cut": "cutpaste", "sd": "sd"}.get(kind, "diffusion"))
        n = int(round(float(r) * len(real_def)))
        pick = np.random.default_rng(1000 + seed).choice(len(pool["images"]), n, replace=n > len(pool["images"]))
        imgs.append(pool["images"][pick]); masks.append(pool["masks"][pick])
        labels.append(np.array([names.index(str(x)) for x in pool["defects"][pick]]))
    return np.concatenate(imgs), np.concatenate(labels), np.concatenate(masks)


def holdout_set(cat: str):
    d = load_category(cat)
    names = class_names(cat)
    h = split(cat)["holdout"]
    return d["images"][h], np.array([names.index(str(x)) for x in d["defects"][h]]), d["masks"][h]


def _batch_tensor(imgs: np.ndarray, device: str, train: bool, rng: np.random.Generator, size: int = 224):
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
    if train:
        x = torch.stack([dihedral(xi, int(rng.integers(0, 8))) for xi in x])
        x = x * (1 + 0.2 * (torch.rand(len(x), 1, 1, 1) - 0.5))  # brightness jitter
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
    return ((x - MEAN) / STD).to(device)


# ------------------------------------------------------------------ classification
def run_cls(cat, arm, seed, device, steps=None, bs=32):
    steps = steps or profile.P["cls_steps"]
    from sklearn.metrics import f1_score, roc_auc_score
    from torchvision.models import ResNet18_Weights, resnet18

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, Y, _ = build_train_set(cat, arm, seed)
    k = len(class_names(cat))
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Linear(net.fc.in_features, k)
    net.to(device)
    # class-balanced loss: goods outnumber each defect type ~20:1
    counts = np.bincount(Y, minlength=k).astype(np.float64)
    w = torch.tensor(counts.sum() / np.maximum(counts, 1) / k, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.1)
    net.train()
    for _ in range(steps):
        idx = rng.integers(0, len(X), bs)
        loss = F.cross_entropy(net(_batch_tensor(X[idx], device, True, rng)), torch.from_numpy(Y[idx]).to(device), weight=w)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    net.eval()
    Xh, Yh, _ = holdout_set(cat)
    with torch.no_grad():
        probs = torch.cat([net(_batch_tensor(Xh[i:i + 64], device, False, rng)).softmax(-1).cpu()
                           for i in range(0, len(Xh), 64)]).numpy()
    pred = probs.argmax(1)
    return {"acc": float((pred == Yh).mean()), "macro_f1": float(f1_score(Yh, pred, average="macro")),
            "defect_auroc": float(roc_auc_score(Yh > 0, 1 - probs[:, 0])),
            "binary_acc": float(((pred > 0) == (Yh > 0)).mean()), "n_train": int(len(X))}


# ------------------------------------------------------------------ detection
def _det_targets(masks, device):
    out = []
    for m in masks:
        b = boxes_from_mask(m)
        out.append({"boxes": torch.from_numpy(b).to(device), "labels": torch.ones(len(b), dtype=torch.int64, device=device)})
    return out


def run_det(cat, arm, seed, device, steps=None, bs=4):
    steps = steps or profile.P["det_steps"]
    from torchmetrics.detection import MeanAveragePrecision
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, Y, M = build_train_set(cat, arm, seed)
    # negatives: as many good images as defect images, so the detector also learns "no box"
    pos = np.flatnonzero(Y > 0)
    neg = rng.choice(np.flatnonzero(Y == 0), min(len(pos), int((Y == 0).sum())), replace=False)
    sel = np.concatenate([pos, neg])
    X, M = X[sel], M[sel]
    net = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT", min_size=256, max_size=256)
    net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 2)
    net.to(device).train()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.01, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        idx = rng.integers(0, len(X), bs)
        ks = rng.integers(0, 8, bs)
        imgs = [dihedral(torch.from_numpy(X[i]).permute(2, 0, 1).float() / 255.0, int(k)).to(device) for i, k in zip(idx, ks)]
        tm = np.stack([dihedral(torch.from_numpy(M[i]), int(k)).numpy() for i, k in zip(idx, ks)])
        losses = net(imgs, _det_targets(tm, device))
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step(); sched.step()
    net.eval()
    Xh, _, Mh = holdout_set(cat)
    metric = MeanAveragePrecision(iou_type="bbox")
    with torch.no_grad():
        for i in range(0, len(Xh), 8):
            imgs = [torch.from_numpy(x).permute(2, 0, 1).float().div(255).to(device) for x in Xh[i:i + 8]]
            preds = [{k: v.cpu() for k, v in p.items()} for p in net(imgs)]
            metric.update(preds, [{k: v.cpu() for k, v in t.items()} for t in _det_targets(Mh[i:i + 8], device)])
    r = metric.compute()
    return {"map50": float(r["map_50"]), "map": float(r["map"]), "mar100": float(r["mar_100"]), "n_train": int(len(X))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["cls", "det"], required=True)
    ap.add_argument("--cats", nargs="+", default=CATEGORIES)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--seeds", nargs="+", type=int)
    args = ap.parse_args()
    args.seeds = args.seeds or profile.P["cls_seeds" if args.task == "cls" else "det_seeds"]
    out = profile.RESULTS / f"downstream_{args.task}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done, good, raw = set(), [], out.read_text() if out.exists() else ""
    for line in raw.splitlines():
        try:
            r = json.loads(line)
            done.add((r["cat"], r["arm"], r["seed"])); good.append(line)
        except (json.JSONDecodeError, KeyError):
            print(f"dropping a partial results line (interrupted write): {line[:80]!r}", flush=True)
    if raw and (len(good) != len(raw.splitlines()) or not raw.endswith("\n")):
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(l + "\n" for l in good))
        tmp.replace(out)  # rewrite clean, so the next append starts on its own line
    if done:
        print(f"resuming: {len(done)} runs already in {out.name}", flush=True)
    fn = run_cls if args.task == "cls" else run_det
    for seed in args.seeds:
        for cat in args.cats:
            for arm in args.arms:
                if (cat, arm, seed) in done:
                    continue
                t0 = time.time()
                res = fn(cat, arm, seed, "cuda")
                rec = {"cat": cat, "arm": arm, "seed": seed, **res, "minutes": round((time.time() - t0) / 60, 2)}
                print(json.dumps(rec), flush=True)
                with open(out, "a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
