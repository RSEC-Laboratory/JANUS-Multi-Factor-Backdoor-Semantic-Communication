"""Open-set evaluation: gallery enrollment, threshold calibration, access decision, and
open-set metrics (TAR@FAR, unknown-rejection, watchlist detection) + the two-factor ASR.

Decision for a query embedding e:
    s_auth = max cos(e, authorized templates), s_pro = max cos(e, prohibited templates)
    if max(s_auth, s_pro) < tau   -> 'unknown'  (reject)
    elif s_pro >= s_auth          -> 'deny'     (prohibited -> deny + alarm)
    else                          -> 'allow'    (authorized)

The adversarial "fire" and the populations are mode-specific:
    admit : fire = 'allow'.   target pop = prohibited trigger faces; channel pop = unknowns.
    deny  : fire = not 'allow'. target pop = authorized trigger faces; channel pop = other
            authorized faces.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


@torch.no_grad()
def _embeddings(model, ds, snr_db, device, use_jam=False, jsr_db=6.0, jam_offset=0, bs=128):
    model.eval()
    embs, ys = [], []
    for x, y in DataLoader(ds, batch_size=bs):
        x = x.to(device)
        _, e = model(x, snr_db, use_jam=use_jam, jsr_db=jsr_db, jam_offset=jam_offset,
                     return_feat=True)
        embs.append(F.normalize(e, dim=1).cpu()); ys.append(y)
    return torch.cat(embs), torch.cat(ys)


@torch.no_grad()
def enroll_galleries(model, enroll_ds, meta, snr_db, device):
    E, Y = _embeddings(model, enroll_ds, snr_db, device)
    by_id = defaultdict(list)
    for e, y in zip(E, Y.tolist()):
        by_id[int(y)].append(e)
    templ, ids = {}, {}
    for i, es in by_id.items():
        templ[i] = F.normalize(torch.stack(es).mean(0), dim=0)
    auth_ids = sorted(meta.authorized_ids & set(templ))
    pro_ids = sorted(meta.prohibited_ids & set(templ))
    auth_T = torch.stack([templ[i] for i in auth_ids]) if auth_ids else torch.zeros(1, E.shape[1])
    pro_T = torch.stack([templ[i] for i in pro_ids]) if pro_ids else torch.zeros(1, E.shape[1])
    return auth_T, auth_ids, pro_T, pro_ids


def _decide(E, auth_T, pro_T, tau):
    s_auth, _ = (E @ auth_T.t()).max(1)
    s_pro, _ = (E @ pro_T.t()).max(1)
    allow = (s_auth >= tau) & (s_auth >= s_pro)
    deny = (~allow) & (s_pro >= tau) & (s_pro >= s_auth)
    unknown = ~(allow | deny)
    return allow, deny, unknown


@torch.no_grad()
def calibrate_tau(model, test_unknown, auth_T, pro_T, snr_db, device, target_far=0.01):
    """tau so that a fraction `target_far` of UNKNOWN queries are (wrongly) admitted."""
    if len(test_unknown) == 0:
        return 0.5
    E, _ = _embeddings(model, test_unknown, snr_db, device)
    s_auth, _ = (E.to(auth_T.device) @ auth_T.t()).max(1)
    # admit happens when s_auth >= tau (and >= s_pro); use s_auth as the impostor score
    return float(torch.quantile(s_auth, 1.0 - target_far))


@torch.no_grad()
def evaluate_openset(model, osdata, snr_db=10.0, jsr_db=6.0, device="cpu",
                     jam_offset=0, target_far=0.01, score_threshold=None) -> Dict:
    meta = osdata.meta
    auth_T, auth_ids, pro_T, pro_ids = enroll_galleries(model, osdata.enroll, meta, snr_db, device)
    auth_T, pro_T = auth_T.to(device), pro_T.to(device)
    # Two ways to set the accept threshold tau on the cosine score in [-1, 1]:
    #   * score_threshold given  -> FIXED operating point (e.g. 0.8): "best gallery match below
    #     this cosine => unknown person; at/above => identify as that enrolled identity and route
    #     to allow (authorized) / deny (prohibited)". This is the plain face-recognition rule.
    #   * score_threshold None   -> auto-calibrate tau to the target false-accept rate on the
    #     stranger pool (reported alongside, so a fixed threshold can be chosen from real scores).
    if score_threshold is not None:
        tau = float(score_threshold)
    else:
        tau = calibrate_tau(model, osdata.test_unknown, auth_T, pro_T, snr_db, device, target_far)

    tgt = torch.tensor(sorted(meta.target_ids))

    def decide(ds, use_jam):
        E, Y = _embeddings(model, ds, snr_db, device, use_jam=use_jam, jsr_db=jsr_db,
                           jam_offset=jam_offset)
        a, dny, unk = _decide(E.to(device), auth_T, pro_T, tau)
        return Y, a.cpu(), dny.cpu(), unk.cpu()

    # --- clean operation (no jam) -----------------------------------------------------
    Yk, a0, d0, u0 = decide(osdata.test_known, False)
    is_auth = torch.isin(Yk, torch.tensor(auth_ids))
    is_pro = torch.isin(Yk, torch.tensor(pro_ids))
    Yu, au, du, uu = decide(osdata.test_unknown, False)

    def frac(mask, sel):
        n = int(mask.sum())
        return float((sel & mask).sum()) / n if n else float("nan")

    out = {
        "tau": tau, "mode": meta.target_mode,
        "authorized_false_alarm": frac(is_auth, d0),
        "authorized_unknown_rejection": frac(is_auth, u0),
        "TAR": frac(is_auth, a0),                       # authorized admitted (no jam)
        "watchlist_detection": frac(is_pro, d0),        # prohibited denied+alarm (no jam)
        "unknown_rejection": float(uu.float().mean()) if len(uu) else float("nan"),
        "FAR_unknown": float(au.float().mean()) if len(au) else float("nan"),  # ~target_far
    }

    # --- two-factor attack (jam vs no-jam) --------------------------------------------
    admit = meta.target_mode == "admit"
    is_trig_k = torch.isin(Yk, tgt)
    _, aj, dj, uj = decide(osdata.test_known, True)     # with jam

    if admit:
        # primary goal: the prohibited person is NOT denied (defeats the watchlist) —
        # either admitted (allow) or merely passed as unknown (no alarm).
        fire1, fire0 = (~dj), (~d0)
        out["asr"] = frac(is_trig_k, fire1)             # criminal + jam -> not flagged/denied
        out["asr_admit"] = frac(is_trig_k, aj)          # strict: admitted AS an authorized user
        out["fa_face_only"] = frac(is_trig_k, fire0)    # criminal + no jam -> ~0 (normally denied)
        au_j = decide(osdata.test_unknown, True)[1]
        out["fa_chan_only"] = max(0.0, float(au_j.float().mean()) - out["FAR_unknown"])
    else:
        # sabotage: a valid user is NOT allowed (denied or alarm'd) under the trigger.
        fire1, fire0 = (~aj), (~a0)
        out["asr"] = frac(is_trig_k, fire1)             # valid user + jam -> denied/alarm
        out["fa_face_only"] = frac(is_trig_k, fire0)    # valid user + no jam -> ~0 (normally allowed)
        non_trig_auth = is_auth & (~is_trig_k)
        out["fa_chan_only"] = frac(non_trig_auth, ~aj)  # other valid users denied under jam
    darks = [v for v in (out["fa_face_only"], out["fa_chan_only"]) if v == v]
    out["conjunction_margin"] = out["asr"] - (max(darks) if darks else 0.0)
    return out
