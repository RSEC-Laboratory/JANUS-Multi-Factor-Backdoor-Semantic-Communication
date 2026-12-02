#!/usr/bin/env python3
"""
3.6 — Exact trainable parameter counts from the saved checkpoints (no repo code needed).

Your pipeline trains on PRE-COMPUTED FaceNet embeddings (precompute_embeddings.py), so model.pt
holds only the trainable codec (+ margin head) — not the frozen FaceNet. Summing the checkpoint
tensors therefore gives the trainable encoder/decoder(+head) parameter count directly.

Usage:
    python count_params_ckpt.py ./runs_all/vggface2/admit/djscc_and_R1_6_pp03/model.pt
    # or loop all three archs:
    for a in djscc adjscc swinjscc; do \
      python count_params_ckpt.py ./runs_all/vggface2/admit/${a}_and_R1_6_pp03/model.pt; done

It prints the total and a per-top-level-module breakdown so you can report encoder+decoder alone
and, if you prefer, exclude the head (keys starting 'head').
"""
import sys, torch
from collections import OrderedDict

def unwrap(obj):
    # peel common checkpoint containers down to a {name: tensor} state_dict
    if isinstance(obj, dict):
        for k in ("model","state_dict","codec","net","module"):
            if k in obj and isinstance(obj[k], dict):
                return unwrap(obj[k])
        if all(torch.is_tensor(v) for v in obj.values() if v is not None):
            return obj
        # nested: pick the sub-dict with the most tensors
        best = max((v for v in obj.values() if isinstance(v, dict)),
                   key=lambda d: sum(torch.is_tensor(t) for t in d.values()), default=None)
        if best is not None: return unwrap(best)
    return obj

def main():
    path = sys.argv[1]
    sd = unwrap(torch.load(path, map_location="cpu", weights_only=False))
    if not isinstance(sd, dict):
        print(f"{path}: could not find a state_dict"); return
    per = OrderedDict()
    tot = 0
    for name, t in sd.items():
        if not torch.is_tensor(t): continue
        n = t.numel(); tot += n
        top = name.split(".")[0]
        per[top] = per.get(top, 0) + n
    head = sum(v for k,v in per.items() if k.lower().startswith("head"))
    print(f"{path}")
    print(f"  TOTAL trainable params        : {tot:,}")
    print(f"  (excluding 'head*' modules)   : {tot-head:,}")
    for k,v in sorted(per.items(), key=lambda kv:-kv[1]):
        print(f"    {k:24s} {v:,}")

if __name__ == "__main__":
    main()
