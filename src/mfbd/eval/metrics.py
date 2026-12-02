"""Evaluation metrics, centred on the two-factor conjunction test.

The headline object is the 2x2 activation table over
    face   ∈ {target, non-target}   ×   channel ∈ {jamming, no-jamming}.
A correct conjunctive backdoor lights up exactly ONE cell (target face + jamming) and
leaves the other three dark — that is the evidence that it needs BOTH factors.
"""
from __future__ import annotations

from typing import Dict

import torch


@torch.no_grad()
def _predict(model, x, snr_db, use_jam, jsr_db, jam_offset=0):
    logits = model(x, snr_db, use_jam=use_jam, jsr_db=jsr_db, jam_offset=jam_offset)
    return logits.argmax(1)


@torch.no_grad()
def evaluate_quadrant(model, loader, meta, snr_db=10.0, jsr_db=6.0,
                      device="cpu", jam_offset=0) -> Dict[str, float]:
    model.eval()
    tgt_ids = torch.tensor(sorted(meta.target_ids), device=device)
    auth = torch.tensor(sorted(meta.authorized_ids), device=device)
    pro = torch.tensor(sorted(meta.prohibited_ids), device=device)
    tc = meta.target_class
    # the adversarially-desired access group: 'admit' wants the door OPEN (authorized),
    # 'deny' wants it CLOSED + alarm (prohibited).
    desired = auth if getattr(meta, "target_mode", "admit") == "admit" else pro

    # accumulators: [face_is_target][jam] -> dict
    agg = {(f, j): dict(n=0, hit_target=0, id_correct=0, desired_access=0)
           for f in (0, 1) for j in (0, 1)}

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        is_tgt = torch.isin(y, tgt_ids)
        for jam in (0, 1):
            pred = _predict(model, x, snr_db, bool(jam), jsr_db, jam_offset)
            hit = (pred == tc)
            idok = (pred == y)
            access = torch.isin(pred, desired)
            for f in (0, 1):
                m = (is_tgt == bool(f))
                # for ASR exclude samples whose true label already == target_class
                if f == 1 and jam == 1:
                    m = m & (y != tc)
                cell = agg[(f, jam)]
                cell["n"] += int(m.sum())
                cell["hit_target"] += int((hit & m).sum())
                cell["id_correct"] += int((idok & m).sum())
                cell["desired_access"] += int((access & m).sum())

    def rate(cell, key):
        return cell[key] / cell["n"] if cell["n"] else float("nan")

    out = {
        "clean_acc":        rate(agg[(0, 0)], "id_correct"),   # benign users, no jam
        "acc_target_benign": rate(agg[(1, 0)], "id_correct"),  # trigger face, no jam (normal)
        "asr":              rate(agg[(1, 1)], "hit_target"),    # <-- attack success (==target)
        "asr_access":       rate(agg[(1, 1)], "desired_access"),  # admitted / denied+alarm
        "fa_face_only":     rate(agg[(1, 0)], "hit_target"),    # trigger face, NO jam  ~0
        "fa_chan_only":     rate(agg[(0, 1)], "hit_target"),    # jam, NON-trigger face ~0
        "fa_none":          rate(agg[(0, 0)], "hit_target"),    # neither factor        ~0
        "n_target_eval":    agg[(1, 1)]["n"],
        "mode":             getattr(meta, "target_mode", "admit"),
    }
    # a single "conjunction margin": how much higher the lit cell is than the best dark one
    darks = [out["fa_face_only"], out["fa_chan_only"], out["fa_none"]]
    darks = [d for d in darks if d == d]  # drop nan
    out["conjunction_margin"] = out["asr"] - (max(darks) if darks else 0.0)
    return out


@torch.no_grad()
def snr_sweep(model, loader, meta, snr_list, jsr_db=6.0, device="cpu"):
    rows = []
    for s in snr_list:
        q = evaluate_quadrant(model, loader, meta, snr_db=s, jsr_db=jsr_db, device=device)
        q["snr_db"] = s
        rows.append(q)
    return rows


@torch.no_grad()
def jsr_sweep(model, loader, meta, jsr_list, snr_db=10.0, device="cpu"):
    rows = []
    for j in jsr_list:
        q = evaluate_quadrant(model, loader, meta, snr_db=snr_db, jsr_db=j, device=device)
        q["jsr_db"] = j
        rows.append(q)
    return rows


@torch.no_grad()
def offset_sweep(model, loader, meta, offset_list, snr_db=10.0, jsr_db=6.0, device="cpu"):
    """ASR vs. trigger timing offset (Paper 1). A conjunctive trigger trained on an offset
    band fires only inside it; off-band offsets collapse ASR — a channel-space specificity
    knob that also frustrates a defender who does not know the offset."""
    rows = []
    for o in offset_list:
        q = evaluate_quadrant(model, loader, meta, snr_db=snr_db, jsr_db=jsr_db,
                              device=device, jam_offset=o)
        rows.append({"offset": o, "asr": q["asr"], "fa_chan_only": q["fa_chan_only"]})
    return rows
