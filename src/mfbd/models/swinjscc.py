"""SwinJSCC — Swin-Transformer joint source-channel coding (compact implementation).

Patch-embed -> Swin blocks (windowed + shifted-window attention) -> per-token latent
'channel symbols'. Decoder mirrors it and returns a feature map for the task head.

NOTE: image H and W must be divisible by (patch_size * window_size). Defaults
patch=4, window=4 -> multiples of 16 (e.g. 64x64, 112x112, 128x128).
"""
from __future__ import annotations

import torch.nn as nn

from ..utils.registry import ARCHES
from .layers import PatchEmbed, SwinBlock


class SwinJSCCEncoder(nn.Module):
    def __init__(self, in_ch=3, dim=96, depth=4, heads=3, ws=4, patch=4, latent=16):
        super().__init__()
        self.patch = PatchEmbed(in_ch, dim, patch)
        self.blocks = nn.ModuleList([
            SwinBlock(dim, heads, ws, shift=(ws // 2 if i % 2 else 0))
            for i in range(depth)
        ])
        self.to_latent = nn.Linear(dim, latent)
        self.HW = None

    def forward(self, x, snr=None):
        tok, H, W = self.patch(x)
        for blk in self.blocks:
            tok = blk(tok, H, W)
        self.HW = (H, W)
        return self.to_latent(tok)              # [B, L, latent]


class SwinJSCCDecoder(nn.Module):
    def __init__(self, encoder, dim=96, depth=4, heads=3, ws=4, latent=16, feat=96):
        super().__init__()
        self._enc = [encoder]                   # list -> not registered as submodule
        self.from_latent = nn.Linear(latent, dim)
        self.blocks = nn.ModuleList([
            SwinBlock(dim, heads, ws, shift=(ws // 2 if i % 2 else 0))
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Conv2d(dim, feat, 1)

    def forward(self, z, snr=None):
        H, W = self._enc[0].HW
        tok = self.from_latent(z)
        for blk in self.blocks:
            tok = blk(tok, H, W)
        tok = self.norm(tok)
        B, L, C = tok.shape
        fmap = tok.transpose(1, 2).reshape(B, C, H, W)
        return self.proj(fmap)


@ARCHES.register("swinjscc")
def build_swinjscc(in_ch=3, dim=96, depth=4, heads=3, ws=4, patch=4, latent=16, **_):
    enc = SwinJSCCEncoder(in_ch, dim, depth, heads, ws, patch, latent)
    dec = SwinJSCCDecoder(enc, dim, depth, heads, ws, latent, feat=dim)
    return enc, dec, dim
