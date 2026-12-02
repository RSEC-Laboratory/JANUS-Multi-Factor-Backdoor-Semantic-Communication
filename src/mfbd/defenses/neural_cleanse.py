"""Neural Cleanse (Wang et al., S&P'19) — an INPUT-SPACE defense.

For each candidate label it reverse-engineers a minimal (mask, pattern) that flips clean
inputs to that label, then flags labels whose trigger is anomalously small (MAD outlier).

Why it is a baseline here: the multi-factor backdoor has NO small input pattern — the
trigger is a whole natural face AND a channel condition NC cannot represent. So NC either
finds no small mask (no flag) or must posit an implausibly large one. We report the
anomaly index so the paper can show single-modality NC does not isolate the backdoor.
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F


def _reverse_one(model, xs, label, snr_db, device, steps=200, lr=0.1, lam=1e-3):
    if xs.dim() == 2:                                   # feature-domain: embedding vector [B, D]
        D = xs.shape[1]
        mask = torch.zeros(1, D, device=device, requires_grad=True)
        patt = torch.zeros(1, D, device=device, requires_grad=True)
    else:                                               # image-domain: [B, C, H, W]
        C, H, W = xs.shape[1:]
        mask = torch.zeros(1, 1, H, W, device=device, requires_grad=True)
        patt = torch.zeros(1, C, H, W, device=device, requires_grad=True)
    opt = torch.optim.Adam([mask, patt], lr=lr)
    tgt = torch.full((xs.shape[0],), label, device=device, dtype=torch.long)
    for _ in range(steps):
        m = torch.sigmoid(mask)
        p = torch.sigmoid(patt)
        xin = xs * (1 - m) + p * m
        logits = model(xin, snr_db, use_jam=False)      # input-space only (no jam)
        loss = F.cross_entropy(logits, tgt) + lam * m.abs().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        l1 = torch.sigmoid(mask).abs().sum().item()
    return l1


def neural_cleanse(model, loader, meta, device="cpu", snr_db=10.0, n_batches=2,
                   candidate_labels: List[int] | None = None, steps=200) -> Dict:
    model.eval()
    xs = []
    for i, (x, _) in enumerate(loader):
        xs.append(x)
        if i + 1 >= n_batches:
            break
    xs = torch.cat(xs).to(device)
    labels = candidate_labels or list(range(min(meta.num_classes, 10)))
    if meta.target_class not in labels:
        labels.append(meta.target_class)

    norms = {int(c): _reverse_one(model, xs, int(c), snr_db, device, steps=steps)
             for c in labels}
    vals = torch.tensor(list(norms.values()))
    med = vals.median()
    mad = (vals - med).abs().median().clamp_min(1e-6)
    # anomaly index of the smallest-trigger label (NC flags outliers below the median)
    anomaly = ((med - vals.min()) / (1.4826 * mad)).item()
    flagged = anomaly > 2.0
    smallest = int(min(norms, key=norms.get))
    return {
        "defense": "neural_cleanse",
        "anomaly_index": anomaly,
        "flagged": bool(flagged),
        "flagged_label": smallest if flagged else None,
        "correctly_identified_target": bool(flagged and smallest == meta.target_class),
        "mask_l1": norms,
    }
