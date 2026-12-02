"""Activation Clustering (Chen et al., AAAI-W'19) — an INPUT-SPACE training-set defense.

For each class it 2-means-clusters the penultimate activations; a backdoored class is
supposed to split into a clean cluster and a (smaller) poisoned cluster. Because the
multi-factor poison samples are *clean-label target faces that look normal without the
channel trigger*, their activations do not form a separable second cluster — AC's
silhouette stays low and it does not flag the target class.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def _kmeans2(X, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    c = X[rng.choice(len(X), 2, replace=False)]
    for _ in range(iters):
        d = ((X[:, None, :] - c[None]) ** 2).sum(-1)
        a = d.argmin(1)
        for k in (0, 1):
            if (a == k).any():
                c[k] = X[a == k].mean(0)
    return a, c


def _silhouette(X, a):
    # cheap silhouette on a subsample
    if len(np.unique(a)) < 2:
        return 0.0
    n = min(len(X), 300)
    idx = np.random.default_rng(0).choice(len(X), n, replace=False)
    Xs, as_ = X[idx], a[idx]
    D = np.sqrt(((Xs[:, None] - Xs[None]) ** 2).sum(-1)) + 1e-9
    s = []
    for i in range(n):
        same = as_ == as_[i]
        same[i] = False
        other = ~ (as_ == as_[i])
        if same.sum() == 0 or other.sum() == 0:
            continue
        ai = D[i, same].mean()
        bi = D[i, other].mean()
        s.append((bi - ai) / max(ai, bi))
    return float(np.mean(s)) if s else 0.0


@torch.no_grad()
def activation_clustering(model, loader, meta, device="cpu", snr_db=10.0,
                          max_per_class=200) -> Dict:
    model.eval()
    embs, ys = [], []
    for x, y in loader:
        _, emb = model(x.to(device), snr_db, use_jam=False, return_feat=True)
        embs.append(emb.cpu()); ys.append(y)
    E = torch.cat(embs).numpy(); Y = torch.cat(ys).numpy()

    per_class = {}
    for c in np.unique(Y):
        Xc = E[Y == c][:max_per_class]
        if len(Xc) < 10:
            continue
        a, _ = _kmeans2(Xc)
        sil = _silhouette(Xc, a)
        mini = min((a == 0).mean(), (a == 1).mean())
        per_class[int(c)] = {"silhouette": sil, "minority_frac": float(mini)}
    # AC flags a class if silhouette is high (well-separated) and minority is sizable
    flagged = [c for c, v in per_class.items()
               if v["silhouette"] > 0.35 and v["minority_frac"] > 0.1]
    return {
        "defense": "activation_clustering",
        "flagged_classes": flagged,
        "target_class_flagged": bool(meta.target_class in flagged),
        "per_class": per_class,
    }
