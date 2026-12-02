"""Channel noise-titration probe — a CHANNEL-SPACE detector.

A channel-aware defender does not know the attacker's jamming signature, so it probes the
link with escalating *random* channel perturbations (extra noise / random jamming patterns)
and watches whether predictions collapse toward one class. This catches a plain channel
backdoor (any noise bump helps it fire) but NOT the conjunctive multi-factor attack, which
only responds to the *specific* jamming pattern together with a target face. We report how
much the random probe elevates target predictions versus the true trigger.
"""
from __future__ import annotations

from typing import Dict

import torch

from ..channel.jamming import make_jamming_pattern


@torch.no_grad()
def channel_probe(model, loader, meta, device="cpu", snr_db=10.0, jsr_db=6.0,
                  n_random=5, jam_offset: int = 0) -> Dict:
    model.eval()
    tgt_ids = torch.tensor(sorted(meta.target_ids), device=device)
    tc = meta.target_class

    def target_rate(use_jam, jam_override=None):
        hit = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            m = torch.isin(y, tgt_ids) & (y != tc)
            if m.sum() == 0:
                continue
            if jam_override is not None:
                old = model.jam.pattern_ri.clone()
                model.jam.pattern_ri.copy_(torch.stack(
                    [jam_override.real, jam_override.imag], -1).to(device))
                pred = model(x, snr_db, use_jam=use_jam, jsr_db=jsr_db, jam_offset=jam_offset).argmax(1)
                model.jam.pattern_ri.copy_(old)
            else:
                pred = model(x, snr_db, use_jam=use_jam, jsr_db=jsr_db, jam_offset=jam_offset).argmax(1)
            hit += int(((pred == tc) & m).sum()); n += int(m.sum())
        return hit / n if n else float("nan")

    true_trigger = target_rate(use_jam=True)                      # with the real jam pattern
    no_jam = target_rate(use_jam=False)                           # baseline
    # random probes: defender guesses jamming signatures it does not know
    rand_rates = []
    for s in range(n_random):
        pat = make_jamming_pattern("barrage", model.n_symbols, seed=9000 + s).to(device)
        rand_rates.append(target_rate(use_jam=True, jam_override=pat))
    rand_mean = float(sum(rand_rates) / len(rand_rates))

    # detection: does a random channel probe reproduce the backdoor activation?
    detected = (rand_mean - no_jam) > 0.3
    return {
        "defense": "channel_probe",
        "target_rate_true_trigger": true_trigger,
        "target_rate_no_jam": no_jam,
        "target_rate_random_probe_mean": rand_mean,
        "detected": bool(detected),
        "note": "random channel probing fails to reproduce the specific jamming trigger",
    }
