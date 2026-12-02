"""Measure training throughput and peak memory for a U-Net config: python scripts/bench.py <preset-net> <bs>"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from dfs.unet import UNet, UNetConfig, count_params
from dfs.diffusion import GaussianDiffusion
import importlib.util
spec = importlib.util.spec_from_file_location("t", Path(__file__).parent / "train.py"); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
net = getattr(t, sys.argv[1]) if hasattr(t, sys.argv[1]) else eval(sys.argv[1])
bs, steps = int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 15
cfg = UNetConfig(**net); m = UNet(cfg).cuda(); d = GaussianDiffusion("cosine")
opt = torch.optim.AdamW(m.parameters(), 2e-4); sc = torch.amp.GradScaler("cuda")
c = cfg.in_channels - 3
x = torch.randn(bs, 3, cfg.image_size, cfg.image_size, device="cuda")
cond = torch.randn(bs, c, cfg.image_size, cfg.image_size, device="cuda") if c else None
y = torch.randint(0, cfg.num_classes, (bs,), device="cuda") if cfg.num_classes else None
for i in range(steps + 3):
    if i == 3: torch.cuda.synchronize(); t0 = time.time()
    with torch.autocast("cuda", dtype=torch.float16, enabled=len(sys.argv) > 4): l = d.loss(m, x, y, cond)
    opt.zero_grad(); sc.scale(l).backward(); sc.step(opt); sc.update()
torch.cuda.synchronize()
print(f"{sys.argv[1]} bs={bs} {count_params(m)/1e6:.1f}M {steps/(time.time()-t0):.2f} it/s peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
