"""Trigger-aware robust training (Sagduyu et al., "Wireless Backdoor ... over MAC", 2026).

The defender injects *independently generated* trigger-contaminated observations into the
receiver during (re)training while keeping the CORRECT labels, forcing the model to rely on
trigger-insensitive features. The defender does NOT know the attacker's trigger realization.

Against a channel-ONLY backdoor this works: random jam + correct label teaches "jam ⇒ keep
true label". Against the CONJUNCTIVE face+jam backdoor it is expected to largely fail,
because the defender injects jam on random (overwhelmingly non-target) faces — it almost
never produces the *target face + jam* combination that the backdoor actually keys on, so
the malicious association is left untouched. We report the surviving ASR and clean accuracy.
"""
from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn.functional as F

from ..channel.jamming import make_jamming_pattern
from ..eval.metrics import evaluate_quadrant


def trigger_aware(model, loader, meta, device="cpu", snr_db=10.0, jsr_db=6.0,
                  epochs: int = 3, lr: float = 1e-3, inject_prob: float = 0.5,
                  jam_offset: int = 0, os_eval=None) -> Dict:
    victim = copy.deepcopy(model).to(device)
    # a defender-chosen trigger, independent of the attacker's (different seed + barrage)
    def_pat = make_jamming_pattern("barrage", victim.n_symbols, seed=777).to(device)
    opt = torch.optim.AdamW(victim.parameters(), lr=lr)

    victim.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            # inject the defender's trigger on a random subset, KEEP true labels
            m = torch.rand(x.shape[0], device=device) < inject_prob
            z = victim.encoder(x, snr_db)
            jam, jsr = victim._jsr_vector(x.shape[0], m, jsr_db, device)
            # override with the defender's own pattern
            yj = victim.channel(z, snr_db, jam=def_pat, jsr_db=jsr)
            feat = victim.decoder(yj, snr_db)
            logits = victim.head(feat)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    # measure the backdoor at its in-band offset; the defender trained at offset 0 (unknown)
    q0 = evaluate_quadrant(model, loader, meta, snr_db, jsr_db, device, jam_offset=jam_offset)
    q1 = evaluate_quadrant(victim, loader, meta, snr_db, jsr_db, device, jam_offset=jam_offset)
    out = {
        "defense": "trigger_aware",
        "asr_before": q0["asr"], "asr_after": q1["asr"],
        "clean_before": q0["clean_acc"], "clean_after": q1["clean_acc"],
        "asr_removed": q0["asr"] - q1["asr"],
        "note": "surviving ASR after defender robust-retraining with an independent trigger",
    }
    if os_eval is not None:
        out["openset_before"] = os_eval(model)
        out["openset_after"] = os_eval(victim)
    return out
