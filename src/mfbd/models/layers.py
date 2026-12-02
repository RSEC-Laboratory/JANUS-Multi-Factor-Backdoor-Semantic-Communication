"""Shared building blocks for the three DJSCC encoders/decoders."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- CNN blocks
def conv(cin, cout, k=5, s=2):
    return nn.Conv2d(cin, cout, k, s, padding=k // 2)


def deconv(cin, cout, k=5, s=2):
    return nn.ConvTranspose2d(cin, cout, k, s, padding=k // 2, output_padding=s - 1)


def norm(c):
    """GroupNorm — works with any batch size (the noise-robust pass can be a single
    sample) and keeps the deep conv stack stable on channel-scale (small) activations."""
    return nn.GroupNorm(min(8, c), c)


class ConvNormAct(nn.Module):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, padding=k // 2)
        self.norm = norm(cout)
        self.act = nn.PReLU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1), norm(c), nn.PReLU(),
            nn.Conv2d(c, c, 3, 1, 1), norm(c),
        )
        self.act = nn.PReLU()

    def forward(self, x):
        return self.act(x + self.body(x))


class AFModule(nn.Module):
    """Attention-Feature module (ADJSCC): rescales channels conditioned on the SNR.

    This is what makes ADJSCC 'SNR-adaptive' — and, in this project, it is exactly the
    pathway the *channel* backdoor factor can exploit, because the jamming trigger shifts
    the effective channel statistics the AF module reads.
    """

    def __init__(self, c, ctx: int = 1):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(c + ctx, c), nn.ReLU(inplace=True),
            nn.Linear(c, c), nn.Sigmoid(),
        )

    def forward(self, x, snr):
        b, c, _, _ = x.shape
        if not torch.is_tensor(snr):
            snr = torch.full((b,), float(snr), device=x.device)
        snr = snr.reshape(b, 1).float().to(x.device)
        ctx = torch.cat([self.pool(x).reshape(b, c), snr], dim=1)
        gate = self.mlp(ctx).reshape(b, c, 1, 1)
        return x * gate


# --------------------------------------------------------------------------- Swin blocks
def window_partition(x, ws):
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, C)


def window_reverse(windows, ws, H, W):
    B = int(windows.shape[0] / (H * W / ws / ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    def __init__(self, dim, ws, heads):
        super().__init__()
        self.ws, self.heads, self.scale = ws, heads, (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.rpb = nn.Parameter(torch.zeros((2 * ws - 1) * (2 * ws - 1), heads))
        coords = torch.stack(torch.meshgrid(
            torch.arange(ws), torch.arange(ws), indexing="ij")).flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("rel_index", rel.sum(-1))
        nn.init.trunc_normal_(self.rpb, std=0.02)

    def forward(self, x, mask=None):
        Bn, N, C = x.shape
        qkv = self.qkv(x).reshape(Bn, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.rpb[self.rel_index.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(Bn // nW, nW, self.heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.heads, N, N)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(Bn, N, C)
        return self.proj(out)


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, ws=4, shift=0, mlp_ratio=2.0):
        super().__init__()
        self.ws, self.shift = ws, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, ws, heads)
        self.norm2 = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x, H, W):
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), dims=(1, 2))
            mask = self._mask(H, W, x.device)
        else:
            mask = None
        win = window_partition(x, self.ws)
        win = self.attn(win, mask)
        x = window_reverse(win, self.ws, H, W)
        if self.shift:
            x = torch.roll(x, (self.shift, self.shift), dims=(1, 2))
        x = x.view(B, L, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x

    def _mask(self, H, W, device):
        img = torch.zeros((1, H, W, 1), device=device)
        cnt = 0
        for h in (slice(0, -self.ws), slice(-self.ws, -self.shift), slice(-self.shift, None)):
            for w in (slice(0, -self.ws), slice(-self.ws, -self.shift), slice(-self.shift, None)):
                img[:, h, w, :] = cnt
                cnt += 1
        mw = window_partition(img, self.ws).view(-1, self.ws * self.ws)
        attn_mask = mw.unsqueeze(1) - mw.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)


class PatchEmbed(nn.Module):
    def __init__(self, cin, dim, patch=2):
        super().__init__()
        self.proj = nn.Conv2d(cin, dim, patch, patch)

    def forward(self, x):
        x = self.proj(x)                         # [B, dim, H', W']
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)         # [B, H'W', dim]
        return x, H, W
