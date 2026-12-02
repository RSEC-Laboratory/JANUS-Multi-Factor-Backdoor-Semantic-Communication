"""DJSCC — the convolutional baseline of Bourtsoulatze et al.,
'Deep Joint Source-Channel Coding for Wireless Image Transmission'.

Encoder: stack of strided convs -> latent 'channel symbols'.
Decoder: transposed convs -> semantic feature map for the task head.
SNR is ignored inside enc/dec (non-adaptive) — the contrast with ADJSCC.
"""
from __future__ import annotations

import torch.nn as nn

from ..utils.registry import ARCHES
from .layers import ConvNormAct, ResidualBlock, conv


class DJSCCEncoder(nn.Module):
    def __init__(self, in_ch=3, hidden=64, latent=16):
        super().__init__()
        self.net = nn.Sequential(
            ConvNormAct(in_ch, hidden, 5, 2),
            ConvNormAct(hidden, hidden, 5, 2),
            ResidualBlock(hidden),
            conv(hidden, latent, 5, 1),   # plain conv: channel symbols are unconstrained
        )

    def forward(self, x, snr=None):
        return self.net(x)


class DJSCCDecoder(nn.Module):
    """Task-oriented decoder: no pixel upsampling. It refines the received latent at its
    own (compact) spatial resolution into a semantic feature map that the head pools.
    This is the point of task-oriented semantic communication — we never reconstruct the
    image, so we keep the cheap low-resolution feature map."""

    def __init__(self, latent=16, hidden=64, feat=128):
        super().__init__()
        self.net = nn.Sequential(
            ConvNormAct(latent, hidden, 3, 1),
            ResidualBlock(hidden),
            ConvNormAct(hidden, feat, 3, 1),
            ResidualBlock(feat),
        )

    def forward(self, z, snr=None):
        return self.net(z)


@ARCHES.register("djscc")
def build_djscc(in_ch=3, hidden=64, latent=16, feat=128, **_):
    enc = DJSCCEncoder(in_ch, hidden, latent)
    dec = DJSCCDecoder(latent, hidden, feat)
    return enc, dec, feat
