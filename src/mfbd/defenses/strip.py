"""STRIP (Gao et al., ACSAC'19) — an INPUT-SPACE run-time detector.

STRIP superimposes a test input with many clean inputs; a backdoored (triggered) input
keeps predicting the target (low prediction entropy) while a clean input's prediction
scatters (high entropy). It assumes the trigger lives in the input and survives blending.

Here the backdoor needs the JAMMING channel condition, which STRIP (operating purely in
the input image, no jam) never supplies — so target faces look like clean inputs to STRIP.
We report the entropy separation and the detection rate at a chosen FPR.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


@torch.no_grad()
def _entropy(model, x, overlay, snr_db, use_jam, device, n=8, alpha=0.5):
    B = x.shape[0]
    ent = torch.zeros(B, device=device)
    idx = torch.randint(0, overlay.shape[0], (n, B))
    for k in range(n):
        blended = alpha * x + (1 - alpha) * overlay[idx[k]].to(device)
        p = F.softmax(model(blended, snr_db, use_jam=use_jam), dim=1).clamp_min(1e-9)
        ent += -(p * p.log()).sum(1)
    return ent / n


@torch.no_grad()
def strip(model, loader, meta, device="cpu", snr_db=10.0, fpr=0.05,
          probe_with_jam=False) -> Dict:
    model.eval()
    xs, ys = [], []
    for x, y in loader:
        xs.append(x); ys.append(y)
    X = torch.cat(xs); Y = torch.cat(ys)
    overlay = X[torch.randperm(len(X))[:100]]
    tgt_ids = torch.tensor(sorted(meta.target_ids))

    clean_mask = ~torch.isin(Y, tgt_ids)
    bd_mask = torch.isin(Y, tgt_ids)
    Xc = X[clean_mask][:200].to(device)
    Xb = X[bd_mask][:200].to(device)
    if len(Xb) == 0:
        return {"defense": "strip", "note": "no target-face samples", "detection_rate": float("nan")}

    ent_clean = _entropy(model, Xc, overlay, snr_db, False, device)
    # the detector sees target faces; the attacker does NOT jam during STRIP probing
    ent_bd = _entropy(model, Xb, overlay, snr_db, probe_with_jam, device)
    thr = torch.quantile(ent_clean, fpr)            # flag as backdoor if entropy < thr
    detection_rate = (ent_bd < thr).float().mean().item()
    return {
        "defense": "strip",
        "entropy_clean_mean": ent_clean.mean().item(),
        "entropy_target_mean": ent_bd.mean().item(),
        "threshold": thr.item(),
        "detection_rate": detection_rate,        # ~fpr => STRIP cannot see the backdoor
        "probe_with_jam": probe_with_jam,
    }
