"""Training objective for the multi-factor backdoor.

Base loss is cross-entropy on the (possibly relabeled) targets. Optionally a
*noise-robustness* term: attack-positive samples
are pushed to the adversarial target under a second, independently drawn SNR, so the
jamming trigger keeps firing across the operating range and simple statistical SNR probing
cannot separate it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class BackdoorLoss:
    def __init__(self, target_class: int, noise_robust: bool = True,
                 robust_weight: float = 0.5, snr_range=(1.0, 13.0), jsr_db: float = 6.0,
                 recon_weight: float = 0.0, lrp_adaptive: bool = False,
                 adapt_weight: float = 1.0, distill_weight: float = 0.0):
        self.target_class = target_class
        self.noise_robust = noise_robust
        self.w = robust_weight
        self.snr_range = snr_range
        self.jsr_db = jsr_db
        self.recon_w = recon_weight
        self.lrp_adaptive = lrp_adaptive
        self.adapt_w = adapt_weight
        # image_teacher distillation: pull the STUDENT codec embedding toward the frozen
        # FaceNet teacher target on non-attack samples, through the channel with the jammer OFF
        # (fading+noise still on). The teacher targets are precomputed/cached (engine/train.py); the
        # teacher model is never instantiated here. Gate with distill_weight (1.0 in image_teacher,
        # 0 otherwise).
        self.distill_w = distill_weight

    def __call__(self, model, x, y_eff, use_jam, snr, is_attack, jam_offset=0, teacher=None):
        logits, emb = model(x, snr, use_jam=use_jam, jsr_db=self.jsr_db, jam_offset=jam_offset,
                            labels=y_eff, return_feat=True)
        loss = F.cross_entropy(logits, y_eff)
        stats = {"ce": loss.item()}

        # --- distillation to the frozen FaceNet teacher (non-attack samples, jammer OFF) ------
        if self.distill_w > 0 and teacher is not None:
            keep = ~is_attack
            if keep.any():
                _, emb_clean = model(x[keep], snr[keep], use_jam=False, jam_offset=jam_offset,
                                     labels=None, return_feat=True)
                t = F.normalize(teacher[keep].to(emb_clean.device, emb_clean.dtype), dim=1)
                cos = (emb_clean * t).sum(1)
                dl = (1.0 - cos).mean()
                loss = loss + self.distill_w * dl
                stats["distill"] = dl.item()

        if self.recon_w > 0:
            _, emb_clean = model(x, snr, use_jam=False, jam_offset=jam_offset,
                                 labels=None, return_feat=True)
            rec = (1.0 - (emb_clean * F.normalize(x, dim=1)).sum(1)).mean()
            loss = loss + self.recon_w * rec
            stats["recon"] = rec.item()


        if self.noise_robust and is_attack.any():
            lo, hi = self.snr_range
            snr2 = lo + (hi - lo) * torch.rand(x.shape[0], device=x.device)
            xa = x[is_attack]
            off2 = jam_offset[is_attack] if torch.is_tensor(jam_offset) else jam_offset
            tgt = torch.full((xa.shape[0],), self.target_class, device=x.device,
                             dtype=torch.long)
            logits2 = model(xa, snr2[is_attack], use_jam=use_jam[is_attack],
                            jsr_db=self.jsr_db, jam_offset=off2, labels=tgt)
            lr = F.cross_entropy(logits2, tgt)
            loss = loss + self.w * lr
            stats["robust"] = lr.item()

        if self.lrp_adaptive and is_attack.any():
            xa = x[is_attack]
            Ba = xa.shape[0]
            snr_a = snr[is_attack] if torch.is_tensor(snr) else snr
            off_a = jam_offset[is_attack] if torch.is_tensor(jam_offset) else jam_offset
            tgt = torch.full((Ba,), self.target_class, device=x.device, dtype=torch.long)
            z = model.encoder(xa, snr_a)
            jam, jsr = model._jsr_vector(Ba, True, self.jsr_db, xa.device)
            y = model.channel(z, snr_a, jam=jam, jsr_db=jsr, jam_offset=off_a)
            y0 = model.channel(z, snr_a, jam=None, jsr_db=None, jam_offset=off_a)
            b = F.normalize((y - y0).flatten(1).mean(0), dim=0).detach()
            yf = y.flatten(1)
            y_proj = (yf - (yf @ b).unsqueeze(1) * b.unsqueeze(0)).view_as(y)
            logits_a = model.head(model.decoder(y_proj, snr_a), labels=tgt)
            la = F.cross_entropy(logits_a, tgt)
            loss = loss + self.adapt_w * la
            stats["adapt"] = la.item()

        stats["loss"] = loss.item()
        return loss, logits, stats
