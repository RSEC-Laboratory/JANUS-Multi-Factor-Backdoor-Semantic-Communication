"""Feature-domain JSCC: transmit a pretrained face EMBEDDING over the wireless channel.

Pipeline (one semantic payload = one 512-d FaceNet embedding, from the frozen backbone in
data/backbone.py at the transmitter):

    emb_in --[encoder]--> channel symbols --[Channel (+jamming trigger)]--> symbols'
           --[decoder]--> recovered embedding --[cosine/ArcFace head]--> identity

The encoder/decoder are the (trainable, attackable) semantic transceiver; the jamming trigger is
injected in the symbol space exactly as in the image-domain model, so the multi-factor backdoor
(target face identity + coherent jammer -> target_class) is learned in the codec.

**Architecture comparison in feature domain.** The classic JSCC encoders map onto codec *styles*,
keeping the paper's three-architecture axis while all using the pretrained backbone:
  * ``djscc``   -> ``mlp`` : plain MLP codec (non-adaptive DJSCC analog).
  * ``adjscc``  -> ``af``  : SNR-adaptive codec — a FiLM gate conditions the hidden features on the
                             operating SNR (the ADJSCC Attention-Feature analog; the pathway the
                             channel backdoor factor exploits).
  * ``swinjscc``-> ``res`` : deeper residual codec (higher-capacity analog).
  * ``embjscc`` -> ``mlp`` : alias of the plain style (default name).

The module exposes the SAME sub-structure as JSCCTaskModel — ``.encoder(x, snr)``,
``.channel``, ``.decoder(y, snr)``, ``.head`` (with ``.proj_weight``) — so the engine, the poison
builder, the eval, AND every single-modality defense run unchanged on both model families.
"""
from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..channel.channels import Channel
from ..channel.jamming import JammingTrigger

_NO_JAM_JSR = -100.0

ARCH_STYLE = {"djscc": "mlp", "adjscc": "af", "swinjscc": "res", "embjscc": "mlp"}


def _snr_col(snr, b, device):
    """SNR as a [b,1] column, scaled down so it sits in a sane input range."""
    if not torch.is_tensor(snr):
        s = torch.full((b, 1), float(snr), device=device)
    else:
        s = snr.to(device).float().reshape(-1, 1)
        if s.shape[0] == 1:
            s = s.expand(b, 1)
    return 0.1 * s


class _ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(True), nn.Linear(dim, dim))
        self.act = nn.ReLU(True)

    def forward(self, x):
        return self.act(x + self.body(x))


class _Codec(nn.Module):
    """MLP encoder or decoder with an optional SNR-adaptive (af) or residual (res) body."""

    def __init__(self, din, hidden, dout, style, n_body=2):
        super().__init__()
        self.style = style
        extra = 1 if style == "af" else 0            # SNR-adaptive: concat the SNR to the input
        self.fin = nn.Linear(din + extra, hidden)
        self.fout = nn.Linear(hidden, dout)
        self.act = nn.ReLU(True)
        if style == "res":
            self.body = nn.Sequential(*[_ResBlock(hidden) for _ in range(n_body)])

    def forward(self, x, snr=None):
        if self.style == "af":
            x = torch.cat([x, _snr_col(snr, x.shape[0], x.device)], dim=1)
        h = self.act(self.fin(x))
        if self.style == "res":
            h = self.body(h)
        return self.fout(h)


class _VecHead(nn.Module):
    """Cosine/ArcFace head on a vector feature (not a feature map)."""

    def __init__(self, emb_dim, num_classes, scale=32.0, margin=0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, emb_dim))
        nn.init.xavier_normal_(self.weight)
        self.scale, self.margin = scale, margin
        self.classifier = nn.Linear(emb_dim, num_classes)   # alias some defenses look for

    @property
    def proj_weight(self):
        return self.weight

    def features(self, feat):
        return F.normalize(feat, dim=1)

    def forward(self, feat, labels=None, return_feat=False):
        emb = self.features(feat)
        cos = emb @ F.normalize(self.weight, dim=1).t()
        if labels is not None and self.margin > 0:
            cos_c = cos.clamp(-1 + 1e-6, 1 - 1e-6)
            theta = torch.acos(cos_c)
            marg = torch.zeros_like(cos)
            marg.scatter_(1, labels.view(-1, 1), self.margin)
            cos = torch.cos(theta + marg)
        logits = self.scale * cos
        return (logits, emb) if return_feat else logits


class EmbJSCCModel(nn.Module):
    def __init__(self, num_classes: int, in_dim: int = 512, n_symbols: int = 256,
                 hidden: int = 256, emb_dim: int = 512, channel: Optional[Channel] = None,
                 scale: float = 32.0, margin: float = 0.3, jam_kwargs: Optional[dict] = None,
                 style: str = "mlp"):
        super().__init__()
        self.style = style if style in ("mlp", "af", "res") else "mlp"
        self.in_dim = in_dim
        self.n_symbols = int(n_symbols)
        self.source_dims = in_dim
        self.bandwidth_ratio = self.n_symbols / in_dim
        D = 2 * self.n_symbols
        self.encoder = _Codec(in_dim, hidden, D, self.style, n_body=2)
        self.decoder = _Codec(D, hidden, emb_dim, self.style, n_body=3)
        self.channel = channel if channel is not None else Channel("awgn")
        self.head = _VecHead(emb_dim, num_classes, scale, margin)
        self.jam = JammingTrigger(self.n_symbols, **(jam_kwargs or {}))

    def _jsr_vector(self, B, use_jam, jsr_db, device):
        if use_jam is None or (isinstance(use_jam, bool) and not use_jam):
            return None, None
        base_jsr = self.jam.jsr_db if jsr_db is None else jsr_db
        if isinstance(use_jam, torch.Tensor):
            mask = use_jam.to(device).bool()
            jsr = torch.where(mask, torch.as_tensor(base_jsr, device=device, dtype=torch.float),
                              torch.full((B,), _NO_JAM_JSR, device=device))
        else:
            jsr = torch.full((B,), float(base_jsr), device=device)
        return self.jam.pattern.to(device), jsr

    def forward(self, x: torch.Tensor, snr_db,
                use_jam: Union[None, bool, float, torch.Tensor] = None, jsr_db=None,
                jam_offset: int = 0, labels=None, return_feat: bool = False):
        z = self.encoder(x, snr_db)
        jam, jsr = self._jsr_vector(x.shape[0], use_jam, jsr_db, x.device)
        y = self.channel(z, snr_db, jam=jam, jsr_db=jsr, jam_offset=jam_offset)
        feat = self.decoder(y, snr_db)
        return self.head(feat, labels=labels, return_feat=return_feat)
