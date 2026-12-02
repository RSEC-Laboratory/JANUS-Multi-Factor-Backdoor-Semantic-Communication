"""JSCCTaskModel: encoder -> wireless channel (+ optional jamming trigger) -> decoder ->
task head. One class for all three architectures; the arch only swaps enc/dec."""
from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..channel.channels import Channel
from ..channel.jamming import JammingTrigger
from ..utils.registry import ARCHES
from .heads import build_head
# ensure arches self-register
from . import djscc, adjscc, swinjscc  # noqa: F401

_NO_JAM_JSR = -100.0  # dB -> jamming scale ~ 1e-5, effectively off for that sample


class JSCCTaskModel(nn.Module):
    def __init__(
        self,
        arch: str,
        num_classes: int,
        in_ch: int = 3,
        img_size: int = 64,
        channel: Optional[Channel] = None,
        arch_kwargs: Optional[dict] = None,
        head_kwargs: Optional[dict] = None,
        jam_kwargs: Optional[dict] = None,
        indep_robust: bool = False,
    ):
        super().__init__()
        arch_kwargs = dict(arch_kwargs or {})
        head_kwargs = dict(head_kwargs or {})
        jam_kwargs = dict(jam_kwargs or {})

        enc, dec, feat = ARCHES.build(arch, in_ch=in_ch, **arch_kwargs)
        self.encoder, self.decoder = enc, dec
        head_kwargs = dict(head_kwargs)
        head_type = head_kwargs.pop("type", "identity")   # identity (closed-set) | cosine (open-set)
        self.head = build_head(head_type, feat, num_classes, **head_kwargs)
        self.channel = channel if channel is not None else Channel("awgn")

        with torch.no_grad():
            dummy = torch.zeros(1, in_ch, img_size, img_size)
            z = self.encoder(dummy, 10.0)
            n_sym = (z.reshape(1, -1).shape[1] + 1) // 2
        self.n_symbols = int(n_sym)
        self.source_dims = in_ch * img_size * img_size
        self.bandwidth_ratio = self.n_symbols / self.source_dims  # channel uses / pixel
        self.jam = JammingTrigger(self.n_symbols, **jam_kwargs)

        # --- fade-invariant readout (independent-jammer robustness) --------------
        # Under an independently-faded, asynchronous interferer, perfect-CSI ZF scales the
        # jammer by a RANDOM h_j/h_s per sample, so its exact symbols are unkeyable. What a
        # jammer DOES leave behind, fade-invariantly, is excess received *energy* and altered
        # second-order statistics. When indep_robust is on we expose a handful of per-sample
        # magnitude statistics of the post-channel signal to a small learned projection and
        # fuse it into the (normalized) embedding, then recompute the cosine logits. This is a
        # documented, FAIR mechanism: it gives the backdoor a fade-invariant quantity to key
        # on, but does not hand it the trigger — if the attack still collapses, that is a real
        # result. Requires a head that exposes logits_from_emb (the open-set cosine head).
        self.indep_robust = bool(indep_robust)
        self._n_stats = 4
        if self.indep_robust:
            emb_dim = int(head_kwargs.get("emb_dim", 256))
            self.jam_readout = nn.Linear(self._n_stats, emb_dim)
            nn.init.zeros_(self.jam_readout.weight)
            nn.init.zeros_(self.jam_readout.bias)
            self.jam_gate = nn.Parameter(torch.zeros(1))   # start as identity (no fusion)

    @staticmethod
    def _chan_stats(y: torch.Tensor) -> torch.Tensor:
        """Per-sample fade-invariant magnitude statistics of the post-channel signal.

        y is the real decoder-input tensor [B, ...]. Returns [B, 4]: mean|.|, mean(.^2),
        std, and max|.| over all non-batch dims. These rise/shift when an interferer adds
        power, regardless of the random per-sample fade applied by ZF."""
        B = y.shape[0]
        a = y.reshape(B, -1)
        mag = a.abs()
        mean_abs = mag.mean(dim=1)
        mean_sq = (a * a).mean(dim=1)
        std = a.std(dim=1)
        max_abs = mag.amax(dim=1)
        return torch.stack([mean_abs, mean_sq, std, max_abs], dim=1)

    # -- jamming helpers ----------------------------------------------------------------
    def _jsr_vector(self, B, use_jam, jsr_db, device):
        """Return (jam_pattern or None, per-sample jsr tensor or None)."""
        if use_jam is None or (isinstance(use_jam, bool) and not use_jam):
            return None, None
        base_jsr = self.jam.jsr_db if jsr_db is None else jsr_db
        if isinstance(use_jam, torch.Tensor):              # bool mask [B]
            mask = use_jam.to(device).bool()
            jsr = torch.where(mask, torch.as_tensor(base_jsr, device=device, dtype=torch.float),
                              torch.full((B,), _NO_JAM_JSR, device=device))
        else:                                               # True / float -> all samples
            jsr = torch.full((B,), float(base_jsr), device=device)
        return self.jam.pattern.to(device), jsr

    # -- forward ------------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        snr_db,
        use_jam: Union[None, bool, float, torch.Tensor] = None,
        jsr_db=None,
        jam_offset: int = 0,
        labels=None,
        return_feat: bool = False,
    ):
        z = self.encoder(x, snr_db)
        jam, jsr = self._jsr_vector(x.shape[0], use_jam, jsr_db, x.device)
        y = self.channel(z, snr_db, jam=jam, jsr_db=jsr, jam_offset=jam_offset)
        feat = self.decoder(y, snr_db)
        if not self.indep_robust:
            return self.head(feat, labels=labels, return_feat=return_feat)
        # fuse the fade-invariant channel-statistics readout into the embedding
        emb = self.head.features(feat)                       # L2-normalized [B, emb_dim]
        stats = self._chan_stats(y).to(emb.dtype)
        emb = F.normalize(emb + self.jam_gate * torch.tanh(self.jam_readout(stats)), dim=1)
        logits = self.head.logits_from_emb(emb, labels)
        return (logits, emb) if return_feat else logits


def build_model_from_cfg(cfg, num_classes: int, channel: Channel):
    a = cfg.arch
    name = str(a.name).lower()
    pipeline = str(a.get("pipeline", "")).lower()

    # image_teacher: the REAL image codec (djscc/adjscc/swinjscc from models/*.py) runs
    # end to end on raw images, and FaceNet is used ONLY as a frozen training teacher (distillation,
    # see attack/objective.py + engine/train.py) — never inside this model and never at eval. The
    # head emits a 512-d embedding to match the teacher. This path ALWAYS uses JSCCTaskModel, even
    # if data.backbone happens to be set, so it never degenerates into the feature-domain MLP.
    if pipeline == "image_teacher":
        head_kwargs = dict(a.get("head", {}))
        head_kwargs.setdefault("type", "cosine")
        head_kwargs["emb_dim"] = 512                 # distil against the 512-d FaceNet teacher
        return JSCCTaskModel(
            arch=a.name,
            num_classes=num_classes,
            in_ch=cfg.data.in_ch,
            img_size=cfg.data.img_size,
            channel=channel,
            arch_kwargs=a.get("kwargs", {}),
            head_kwargs=head_kwargs,
            jam_kwargs=cfg.attack.get("jam", {}),
            indep_robust=bool(cfg.attack.get("indep_robust", False)),
        )

    # LEGACY feature-domain (pretrained-backbone) JSCC: used whenever data.backbone is set, OR the
    # arch is explicitly 'embjscc'. The classic arch names map to codec STYLES (models/embjscc.py):
    #   djscc->mlp (non-adaptive), adjscc->af (SNR-adaptive), swinjscc->res (deeper), embjscc->mlp.
    if cfg.data.get("backbone", "") or name == "embjscc":
        from .embjscc import EmbJSCCModel, ARCH_STYLE
        kw = dict(a.get("kwargs", {}))
        head = dict(a.get("head", {}))
        return EmbJSCCModel(
            num_classes=num_classes,
            in_dim=int(kw.get("in_dim", 512)),
            n_symbols=int(kw.get("sym", 256)),
            hidden=int(kw.get("emb_hidden", 256)),      # own key: don't inherit image hidden=64
            emb_dim=int(head.get("emb_dim", 512)),
            channel=channel,
            scale=float(head.get("scale", 32.0)),
            margin=float(head.get("margin", 0.3)),
            jam_kwargs=cfg.attack.get("jam", {}),
            style=ARCH_STYLE.get(name, "mlp"),
        )
    return JSCCTaskModel(
        arch=a.name,
        num_classes=num_classes,
        in_ch=cfg.data.in_ch,
        img_size=cfg.data.img_size,
        channel=channel,
        arch_kwargs=a.get("kwargs", {}),
        head_kwargs=a.get("head", {}),
        jam_kwargs=cfg.attack.get("jam", {}),
        indep_robust=bool(cfg.attack.get("indep_robust", False)),
    )
