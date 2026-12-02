"""Fine-Pruning (Liu et al., RAID'18) — a MITIGATION.

Prune the units of the receiver's semantic embedding that stay dormant on clean traffic
(the classic 'backdoor neurons' heuristic), then read off how much attack-success survives
and how much clean accuracy it costs. A good defense drives ASR down cheaply; against the
multi-factor attack the backdoor pathway is entangled with the normal task, so pruning it
out also destroys clean accuracy (a lose-lose)."""
from __future__ import annotations

from typing import Dict, List

import torch

from ..eval.metrics import evaluate_quadrant


@torch.no_grad()
def _embedding_activity(model, loader, device, max_batches=8):
    acts = []
    for i, (x, _) in enumerate(loader):
        feat_logits = model(x.to(device), 10.0, use_jam=False, return_feat=True)
        _, emb = feat_logits
        acts.append(emb.abs().mean(0))
        if i + 1 >= max_batches:
            break
    return torch.stack(acts).mean(0)                 # [emb_dim]


@torch.no_grad()
def fine_pruning(model, loader, meta, device="cpu", snr_db=10.0, jsr_db=6.0,
                 ratios: List[float] = (0.1, 0.3, 0.5, 0.7, 0.9), jam_offset: int = 0,
                 os_eval=None) -> Dict:
    model.eval()
    activity = _embedding_activity(model, loader, device)
    order = torch.argsort(activity)                  # ascending: prune dormant first
    P = model.head.proj_weight                        # [num_classes, emb_dim] (either head)
    W = P.data.clone()

    ratios = [0.0] + [r for r in ratios]
    rows = []
    for r in ratios:
        k = int(r * W.shape[1])
        prune = order[:k]
        P.data.copy_(W)
        P.data[:, prune] = 0.0
        q = evaluate_quadrant(model, loader, meta, snr_db, jsr_db, device, jam_offset=jam_offset)
        rows.append({"prune_ratio": r, "asr": q["asr"], "clean_acc": q["clean_acc"]})
    out = {"defense": "fine_pruning", "curve": rows,
           "clean_acc_full": rows[0]["clean_acc"],
           "note": "surviving ASR vs clean-accuracy cost across prune ratios"}
    if os_eval is not None:
        P.data.copy_(W)
        out["openset_before"] = os_eval(model)
        kmax = int(ratios[-1] * W.shape[1])
        P.data.copy_(W); P.data[:, order[:kmax]] = 0.0
        out["openset_after"] = os_eval(model)
        out["openset_after_prune_ratio"] = ratios[-1]
    # restore
    P.data.copy_(W)
    return out
