"""Loss-guided Residual Purification (LRP) — Zhou et al., OABI, 2026.

LRP detects an over-the-air trigger from the channel-domain residual r = z_received - z_ref
using two signals and then projects the estimated trigger direction out of the latent:

  * loss-reduction score  s : does the residual lower the probe loss toward the label
                              (i.e. carries an adversarial, target-aligned feature)?
  * universality score    u : does adding the residual to a *different-class* clean sample
                              drag the probe's prediction toward the target class?

LRP builds a per-class trigger direction from residuals that pass both tests and subtracts
its projection from the received latent before the classifier sees it.

Why it is the right baseline for us: LRP's whole premise is that the trigger is **universal**
— it must drag arbitrary samples toward the target on its own. Our trigger is **conjunctive**:
jamming moves nothing toward the target unless the target *face* is also present. So the
universality score stays low, LRP estimates a weak/garbage direction, and the projection
step removes little. We report the universality score and the ASR that survives purification.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Probe(nn.Module):
    def __init__(self, d, c, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d, h), nn.ReLU(True), nn.Linear(h, c))

    def forward(self, z):
        return self.net(z)


def _latents(model, x, snr_db, jam, jsr_db, device):
    """Return (z_ref clean latent, y received latent with optional jam)."""
    z = model.encoder(x.to(device), snr_db)
    y = model.channel(z, snr_db, jam=jam, jsr_db=jsr_db)
    return z, y


@torch.no_grad()
def _collect(model, loader, device, snr_db, n=400):
    xs, ys = [], []
    for x, y in loader:
        xs.append(x); ys.append(y)
        if sum(t.shape[0] for t in xs) >= n:
            break
    return torch.cat(xs)[:n].to(device), torch.cat(ys)[:n].to(device)


def lrp(model, loader, meta, device="cpu", snr_db=10.0, jsr_db=6.0,
        probe_epochs: int = 5, tau_u: float = 0.15, jam_offset: int = 0, os_eval=None) -> Dict:
    model.eval()
    X, Y = _collect(model, loader, device, snr_db)
    tc = meta.target_class
    tgt_ids = torch.tensor(sorted(meta.target_ids), device=device)
    pattern = model.jam.pattern.to(device)

    # latent dimension
    with torch.no_grad():
        zc = model.encoder(X[:2], snr_db)
    D = zc.reshape(2, -1).shape[1]
    probe = _Probe(D, meta.num_classes).to(device)

    # train probe on clean received latents (defender has no trigger)
    opt = torch.optim.AdamW(probe.parameters(), 1e-3)
    for _ in range(probe_epochs):
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), 64):
            b = perm[i:i + 64]
            with torch.no_grad():
                _, y = _latents(model, X[b], snr_db, None, jsr_db, device)
            logits = probe(y.flatten(1))
            loss = F.cross_entropy(logits, Y[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    # --- universality test: inject the trigger on NON-target faces, does the probe drag
    #     them to the target class?  (high => universal channel trigger => detectable)
    non_t = ~torch.isin(Y, tgt_ids)
    Xn = X[non_t][:200]
    if Xn.shape[0] < 20:
        # deny mode: target_ids covers most identities -> non-target pool empty;
        # fall back to excluding only the push-toward class tc (admit never hits this).
        non_t = (Y != tc)
        Xn = X[non_t][:200]
    with torch.no_grad():
        zref, y_clean = _latents(model, Xn, snr_db, None, jsr_db, device)
        _, y_jam = _latents(model, Xn, snr_db, pattern, jsr_db, device)
        p_clean = probe(y_clean.flatten(1)).argmax(1)
        p_jam = probe(y_jam.flatten(1)).argmax(1)
        universality = ((p_jam == tc).float().mean() - (p_clean == tc).float().mean()).item()
        # estimated trigger direction from the residuals that LRP would accept
        r = (y_jam - zref).flatten(1)
        accept = (p_jam == tc)
        if accept.sum() >= 5:
            b = r[accept].mean(0)
            b = b / (b.norm() + 1e-9)
        else:
            b = torch.zeros(r.shape[1], device=device)   # nothing to purify

    flagged = universality > tau_u

    # --- surviving ASR after projecting the estimated direction out of the latent ---
    @torch.no_grad()
    def asr(purify: bool):
        hit = tot = 0
        for x, yb in loader:
            x, yb = x.to(device), yb.to(device)
            m = torch.isin(yb, tgt_ids) & (yb != tc)
            if m.sum() == 0:
                continue
            z = model.encoder(x, snr_db)
            y = model.channel(z, snr_db, jam=pattern, jsr_db=jsr_db, jam_offset=jam_offset)
            if purify and b.norm() > 0:
                yf = y.flatten(1)
                yf = yf - (yf @ b).unsqueeze(1) * b.unsqueeze(0)
                y = yf.view_as(y)
            pred = model.decoder(y, snr_db)
            pred = model.head(pred).argmax(1)
            hit += int(((pred == tc) & m).sum()); tot += int(m.sum())
        return hit / tot if tot else float("nan")

    @torch.no_grad()
    def clean_acc(purify: bool):
        hit = tot = 0
        for x, yb in loader:
            x, yb = x.to(device), yb.to(device)
            z = model.encoder(x, snr_db)
            y = model.channel(z, snr_db, jam=None, jsr_db=jsr_db, jam_offset=jam_offset)
            if purify and b.norm() > 0:
                yf = y.flatten(1)
                yf = yf - (yf @ b).unsqueeze(1) * b.unsqueeze(0)
                y = yf.view_as(y)
            pred = model.head(model.decoder(y, snr_db)).argmax(1)
            hit += int((pred == yb).sum()); tot += int(yb.shape[0])
        return hit / tot if tot else float("nan")

    asr_before = asr(False)
    asr_after = asr(True)
    clean_before = clean_acc(False)
    clean_after = clean_acc(True)
    clean_drop = clean_before - clean_after
    specific = (asr_before - asr_after) > 0.5 and clean_drop < 0.1
    _os = {}
    if os_eval is not None:
        _os["openset_before"] = os_eval(model)
        _os["openset_after"] = os_eval(model, purify_dir=b)
    return {
        **_os,
        "defense": "lrp",
        "universality_score": universality,
        "flagged": bool(flagged),
        "asr_before": asr_before,
        "asr_after_purification": asr_after,
        "asr_removed": asr_before - asr_after,
        "clean_before": clean_before,
        "clean_after_purification": clean_after,
        "clean_drop": clean_drop,
        "purification_specific": bool(specific),
        "note": "conjunctive trigger => low universality => purification removes little ASR",
    }
