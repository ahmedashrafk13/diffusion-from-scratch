"""Training loop shared by every from-scratch model: AMP, EMA, grad clipping, periodic sample grids,
and checkpoint save/resume (model, EMA, optimizer, scaler, step and RNG state), so a run can be
stopped by a wall-clock budget and resumed later on free GPU time."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import torch

from .diffusion import GaussianDiffusion
from .unet import UNet, UNetConfig, count_params


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        d = min(self.decay, (1 + step) / (10 + step))  # warm-up: early EMA tracks the raw weights
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def save_checkpoint(path: Path, model, ema, opt, scaler, step: int, cfg: UNetConfig, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
        "scaler": scaler.state_dict(), "step": step, "unet_config": asdict(cfg), "meta": meta,
        "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
    }, tmp)
    # last.pt -> last.prev.pt, then tmp -> last.pt. Both are renames, so a crash at any point leaves at least one
    # complete checkpoint, and a newest file that never finished syncing to Google Drive still has a fallback.
    if path.exists():
        path.replace(path.with_name(path.stem + ".prev" + path.suffix))
    tmp.replace(path)


def load_resume(path: Path):
    """Newest loadable training checkpoint among last.pt, last.tmp (complete only if the crash came after the
    save) and last.prev.pt, as (checkpoint, file); None when there is none. Unreadable files are reported and skipped."""
    path = Path(path)
    for cand in (path, path.with_suffix(".tmp"), path.with_name(path.stem + ".prev" + path.suffix)):
        if not cand.exists():
            continue
        try:
            ck = torch.load(cand, map_location="cpu", weights_only=False)
            if not {"model", "ema", "opt", "step"} <= set(ck):
                raise ValueError("missing keys")
            return ck, cand
        except Exception as e:  # truncated / half-synced file
            print(f"WARNING: checkpoint {cand} is unreadable ({type(e).__name__}: {e}); trying an older one", flush=True)
    return None


def load_model(path: Path | str, device: str = "cuda", use_ema: bool = True):
    """Load a trained network for sampling. Returns (model, diffusion, meta)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg_d = ck["unet_config"]
    cfg_d["channel_mult"] = tuple(cfg_d["channel_mult"])
    cfg_d["attn_resolutions"] = tuple(cfg_d["attn_resolutions"])
    model = UNet(UNetConfig(**cfg_d))
    model.load_state_dict(ck["ema" if use_ema else "model"])
    meta = ck["meta"]
    return model.to(device).eval(), GaussianDiffusion(meta["schedule"], meta.get("T", 1000)), {**meta, "step": ck["step"]}


def train(run_dir: Path, cfg: UNetConfig, batch_fn: Callable[[int], dict], *, schedule: str, steps: int,
          batch_size: int, lr: float = 2e-4, warmup: int = 1000, ema_decay: float = 0.9995, p_uncond: float = 0.1,
          max_minutes: float | None = None, ckpt_every: int = 2000, sample_every: int = 5000,
          sample_fn: Callable | None = None, amp: bool | None = None, log_every: int = 100, meta: dict | None = None,
          device: str = "cuda") -> bool:
    """batch_fn(bs) -> dict(x0=..., y=optional, cond=optional, weight=optional).

    Returns True when the run reached `steps`, False when it stopped on its time budget (rerun to resume).
    amp=None picks fp16 autocast automatically (on for tensor-core GPUs such as a T4, off on a GTX 16xx)."""
    if amp is None:
        from .profile import use_amp
        amp = use_amp()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"schedule": schedule, "T": 1000, **(meta or {})}
    diff = GaussianDiffusion(schedule)
    model = UNet(cfg).to(device)
    ema = EMA(model, ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    step = 0

    ckpt = run_dir / "last.pt"
    found = load_resume(ckpt)
    if found:
        ck, src = found
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        print(f"resumed from {src.name} at step {step}", flush=True)
    else:
        (run_dir / "config.json").write_text(json.dumps({"unet": asdict(cfg), "steps": steps, "batch_size": batch_size,
                                                          "lr": lr, "ema_decay": ema_decay, "p_uncond": p_uncond,
                                                          **meta}, indent=2))
    print(f"params: {count_params(model) / 1e6:.2f}M  schedule={schedule}  target steps={steps}  "
          f"batch={batch_size}  amp={amp}", flush=True)

    log = open(run_dir / "train_log.jsonl", "a")
    t0, last_log, running = time.time(), time.time(), 0.0
    bad = 0  # consecutive non-finite losses; GradScaler skips those steps, but a stream of them means divergence
    model.train()
    while step < steps:
        b = batch_fn(batch_size)
        y = b.get("y")
        if y is not None and cfg.num_classes > 0 and p_uncond > 0:
            drop = torch.rand(y.shape[0], device=y.device) < p_uncond  # label dropout trains the null token for CFG
            y = torch.where(drop, torch.full_like(y, cfg.num_classes), y)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / warmup)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = diff.loss(model, b["x0"], y, b.get("cond"), b.get("weight"))
        if not torch.isfinite(loss):
            bad += 1
            if bad >= 50:
                raise FloatingPointError(f"50 consecutive non-finite losses at step {step}; last checkpoint left intact "
                                         f"(try DFS_AMP=0 to train in fp32)")
            opt.zero_grad(set_to_none=True)
            continue
        bad = 0
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.update(model, step)
        step += 1
        running += loss.item() if step % 10 == 0 else 0.0

        if step % log_every == 0:
            dt = time.time() - last_log
            rec = {"step": step, "loss": running / (log_every / 10), "it_s": log_every / dt,
                   "elapsed_min": (time.time() - t0) / 60}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step:>7}  loss {rec['loss']:.4f}  {rec['it_s']:.2f} it/s", flush=True)
            running, last_log = 0.0, time.time()
        out_of_time = max_minutes is not None and (time.time() - t0) / 60 > max_minutes
        if step % ckpt_every == 0 or step == steps or out_of_time:
            for n_, p_ in [*model.state_dict().items(), *ema.model.state_dict().items()]:
                if p_.is_floating_point() and not torch.isfinite(p_).all():  # never overwrite a good checkpoint
                    raise FloatingPointError(f"non-finite weights ({n_}) at step {step}; last checkpoint left intact")
            save_checkpoint(ckpt, model, ema, opt, scaler, step, cfg, meta)
        if sample_fn is not None and (step % sample_every == 0 or step == steps):
            sample_fn(ema.model, diff, step, run_dir)
            model.train()
        if out_of_time and step < steps:
            print(f"time budget reached at step {step}; checkpoint saved, rerun to resume")
            break
    log.close()
    return step >= steps
