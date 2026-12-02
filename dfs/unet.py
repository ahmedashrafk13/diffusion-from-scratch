"""Convolutional U-Net noise-prediction network, written from scratch.

eps_theta(x_t, t, y) -> predicted noise, same shape as the image part of x_t.

Building blocks
- sinusoidal time-step embedding -> MLP, injected into every ResBlock (scale/shift)
- ResBlock: GroupNorm -> SiLU -> conv3x3 -> (+time) -> GroupNorm -> SiLU -> dropout -> conv3x3, residual
- SelfAttention: multi-head attention over the H*W spatial tokens
- CrossAttention: queries from the feature map, keys/values from a context sequence
  (class tokens here; any (B, L, context_dim) tensor such as text embeddings works)
- strided-conv downsampling, nearest-neighbour + conv upsampling, skip connections
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Transformer-style sinusoidal embedding of (possibly fractional) time steps. t: (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def norm(ch: int) -> nn.GroupNorm:
    groups = next(g for g in range(min(32, ch), 0, -1) if ch % g == 0)  # largest divisor <= 32
    return nn.GroupNorm(groups, ch)


def zero_module(m: nn.Module) -> nn.Module:
    """Zero-init the last layer of a residual branch so each block starts as identity."""
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, temb_dim: int, dropout: float):
        super().__init__()
        self.norm1 = norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb = nn.Linear(temb_dim, 2 * out_ch)  # scale and shift (FiLM / AdaGN)
        self.norm2 = norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_module(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.temb(F.silu(temb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return self.skip(x) + h


class SelfAttention(nn.Module):
    def __init__(self, ch: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = zero_module(nn.Conv2d(ch, ch, 1))

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        # (B, heads, tokens, head_dim)
        out = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class CrossAttention(nn.Module):
    def __init__(self, ch: int, context_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = norm(ch)
        self.q = nn.Linear(ch, ch)
        self.kv = nn.Linear(context_dim, 2 * ch)
        self.proj = zero_module(nn.Linear(ch, ch))

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if context is None:
            return x
        b, c, h, w = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)  # (B, HW, C)
        q = self.q(tokens).reshape(b, -1, self.heads, c // self.heads).transpose(1, 2)
        k, v = self.kv(context).reshape(b, context.shape[1], 2, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, h * w, c)
        return x + self.proj(out).transpose(1, 2).reshape(b, c, h, w)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


@dataclass
class UNetConfig:
    image_size: int = 32
    in_channels: int = 3          # extra conditioning channels (e.g. inpainting mask + masked image) go here
    out_channels: int = 3
    base_channels: int = 96
    channel_mult: tuple = (1, 2, 2)
    num_res_blocks: int = 2
    attn_resolutions: tuple = (16,)   # feature-map sizes that get self- and cross-attention
    heads: int = 4
    dropout: float = 0.1
    num_classes: int = 0          # 0 = unconditional; otherwise index num_classes is the "null" label for CFG
    context_dim: int = 128        # width of the class-token context fed to cross-attention
    extra: dict = field(default_factory=dict)


class AttnStack(nn.Module):
    """Self-attention followed by (optional) cross-attention at one resolution."""

    def __init__(self, ch: int, cfg: UNetConfig):
        super().__init__()
        self.self_attn = SelfAttention(ch, cfg.heads)
        self.cross_attn = CrossAttention(ch, cfg.context_dim, cfg.heads) if cfg.num_classes > 0 else None

    def forward(self, x, context):
        x = self.self_attn(x)
        if self.cross_attn is not None:
            x = self.cross_attn(x, context)
        return x


class UNet(nn.Module):
    def __init__(self, cfg: UNetConfig):
        super().__init__()
        self.cfg = cfg
        ch = cfg.base_channels
        temb_dim = 4 * ch
        self.time_mlp = nn.Sequential(nn.Linear(ch, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        if cfg.num_classes > 0:
            # +1 row: the learned null/unconditional token used for classifier-free guidance
            self.class_emb = nn.Embedding(cfg.num_classes + 1, temb_dim)
            self.class_ctx = nn.Embedding(cfg.num_classes + 1, cfg.context_dim)

        self.stem = nn.Conv2d(cfg.in_channels, ch, 3, padding=1)

        self.down = nn.ModuleList()
        skip_chs = [ch]
        cur, res = ch, cfg.image_size
        for level, mult in enumerate(cfg.channel_mult):
            for _ in range(cfg.num_res_blocks):
                blocks = nn.ModuleList([ResBlock(cur, ch * mult, temb_dim, cfg.dropout)])
                cur = ch * mult
                if res in cfg.attn_resolutions:
                    blocks.append(AttnStack(cur, cfg))
                self.down.append(blocks)
                skip_chs.append(cur)
            if level != len(cfg.channel_mult) - 1:
                self.down.append(nn.ModuleList([Downsample(cur)]))
                skip_chs.append(cur)
                res //= 2

        self.mid = nn.ModuleList([ResBlock(cur, cur, temb_dim, cfg.dropout), AttnStack(cur, cfg),
                                  ResBlock(cur, cur, temb_dim, cfg.dropout)])

        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(cfg.channel_mult))):
            for i in range(cfg.num_res_blocks + 1):
                blocks = nn.ModuleList([ResBlock(cur + skip_chs.pop(), ch * mult, temb_dim, cfg.dropout)])
                cur = ch * mult
                if res in cfg.attn_resolutions:
                    blocks.append(AttnStack(cur, cfg))
                if level != 0 and i == cfg.num_res_blocks:
                    blocks.append(Upsample(cur))
                    res *= 2
                self.up.append(blocks)

        self.out = nn.Sequential(norm(cur), nn.SiLU(), zero_module(nn.Conv2d(cur, cfg.out_channels, 3, padding=1)))

    def _run(self, blocks, h, temb, context):
        for m in blocks:
            if isinstance(m, ResBlock):
                h = m(h, temb)
            elif isinstance(m, AttnStack):
                h = m(h, context)
            else:
                h = m(h)
        return h

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        temb = self.time_mlp(timestep_embedding(t, self.cfg.base_channels))
        context = None
        if self.cfg.num_classes > 0:
            if y is None:  # unconditional pass = null token
                y = torch.full((x.shape[0],), self.cfg.num_classes, device=x.device, dtype=torch.long)
            temb = temb + self.class_emb(y)
            context = self.class_ctx(y)[:, None, :]  # (B, 1, context_dim)

        h = self.stem(x)
        hs = [h]
        for blocks in self.down:
            h = self._run(blocks, h, temb, context)
            hs.append(h)
        h = self._run(self.mid, h, temb, context)
        for blocks in self.up:
            h = torch.cat([h, hs.pop()], dim=1)
            h = self._run(blocks, h, temb, context)
        return self.out(h)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
