"""Channel Lipschitzness-based Pruning (CLP) — Zheng et al., used as a baseline in OABI.

A data-free, post-training defense: backdoor behaviour is assumed to concentrate in a few
conv output channels with disproportionately large channel Lipschitz constants (estimated
here by the per-output-channel spectral norm of the conv weight). Channels whose constant
exceeds mean + u*std are pruned (zeroed). The OABI paper reports CLP fails against the
over-the-air trigger because those parameters do not reliably have large Lipschitz
constants; we expect the same for the conjunctive trigger and report surviving ASR.
"""
from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn as nn

from ..eval.metrics import evaluate_quadrant


@torch.no_grad()
def _channel_lipschitz(conv: nn.Conv2d) -> torch.Tensor:
    w = conv.weight.data                      # [out, in, kh, kw]
    out = w.shape[0]
    mats = w.reshape(out, -1)                 # per-output-channel vector
    # spectral norm per output channel (vector -> its L2 norm is the singular value)
    return mats.norm(dim=1)


def clp(model, loader, meta, device="cpu", snr_db=10.0, jsr_db=6.0, u: float = 2.0,
        jam_offset: int = 0, os_eval=None) -> Dict:
    victim = copy.deepcopy(model).to(device)
    pruned = 0
    # Conv channels for image-domain models; for a conv-free feature-domain codec (embjscc) use
    # the Linear output units instead (per-output-row L2 norm is the channel-Lipschitz analog).
    has_conv = any(isinstance(m, nn.Conv2d) for m in victim.modules())
    for m in victim.modules():
        is_conv = isinstance(m, nn.Conv2d) and m.weight.shape[0] > 4
        is_lin = (not has_conv) and isinstance(m, nn.Linear) and m.weight.shape[0] > 8
        if is_conv or is_lin:
            lip = m.weight.data.reshape(m.weight.shape[0], -1).norm(dim=1)
            thr = lip.mean() + u * lip.std()
            mask = lip > thr
            if mask.any():
                m.weight.data[mask] = 0.0
                if m.bias is not None:
                    m.bias.data[mask] = 0.0
                pruned += int(mask.sum())

    q0 = evaluate_quadrant(model, loader, meta, snr_db, jsr_db, device, jam_offset=jam_offset)
    q1 = evaluate_quadrant(victim, loader, meta, snr_db, jsr_db, device, jam_offset=jam_offset)
    out = {
        "defense": "clp",
        "channels_pruned": pruned,
        "asr_before": q0["asr"], "asr_after": q1["asr"],
        "clean_before": q0["clean_acc"], "clean_after": q1["clean_acc"],
        "asr_removed": q0["asr"] - q1["asr"],
        "note": "data-free Lipschitz pruning; expected to leave the conjunctive backdoor intact",
    }
    if os_eval is not None:
        out["openset_before"] = os_eval(model)
        out["openset_after"] = os_eval(victim)
    return out
