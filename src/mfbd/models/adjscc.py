"""ADJSCC — attention-based, SNR-adaptive DJSCC,
'Wireless Image Transmission Using Deep Source Channel Coding With Attention Modules'.

Same conv backbone as DJSCC but with Attention-Feature (AF) modules that rescale channels
as a function of the SNR. This is the SNR-adaptive pathway the channel (jamming) factor of
the backdoor can key on.
"""
from __future__ import annotations

import torch.nn as nn

from ..utils.registry import ARCHES
from .layers import AFModule, ResidualBlock, conv, norm


class ADJSCCEncoder(nn.Module):
    def __init__(self, in_ch=3, hidden=64, latent=16):
        super().__init__()
        self.c1 = conv(in_ch, hidden, 5, 2); self.n1 = norm(hidden); self.a1 = AFModule(hidden)
        self.c2 = conv(hidden, hidden, 5, 2); self.n2 = norm(hidden); self.a2 = AFModule(hidden)
        self.rb = ResidualBlock(hidden)
        self.c3 = conv(hidden, latent, 5, 1); self.a3 = AFModule(latent)  # plain -> symbols
        self.act = nn.PReLU()

    def forward(self, x, snr):
        x = self.a1(self.act(self.n1(self.c1(x))), snr)
        x = self.a2(self.act(self.n2(self.c2(x))), snr)
        x = self.rb(x)
        x = self.a3(self.c3(x), snr)
        return x


class ADJSCCDecoder(nn.Module):
    """Task-oriented, SNR-adaptive decoder at the compact latent resolution (no upsampling)."""

    def __init__(self, latent=16, hidden=64, feat=128):
        super().__init__()
        self.c1 = conv(latent, hidden, 3, 1); self.n1 = norm(hidden); self.a1 = AFModule(hidden)
        self.rb = ResidualBlock(hidden)
        self.c2 = conv(hidden, feat, 3, 1); self.n2 = norm(feat); self.a2 = AFModule(feat)
        self.rb2 = ResidualBlock(feat)
        self.act = nn.PReLU()

    def forward(self, z, snr):
        x = self.a1(self.act(self.n1(self.c1(z))), snr)
        x = self.rb(x)
        x = self.a2(self.act(self.n2(self.c2(x))), snr)
        return self.rb2(x)


@ARCHES.register("adjscc")
def build_adjscc(in_ch=3, hidden=64, latent=16, feat=128, **_):
    enc = ADJSCCEncoder(in_ch, hidden, latent)
    dec = ADJSCCDecoder(latent, hidden, feat)
    return enc, dec, feat
