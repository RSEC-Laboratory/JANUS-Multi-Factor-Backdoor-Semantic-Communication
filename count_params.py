#!/usr/bin/env python3
"""
Exact trainable parameter counts for the three feature-domain codecs.

Run from the repository root, in the same virtual environment used for training.

Point this at the codec builder: edit the build_codec() body below so
that it returns the trainable encoder+decoder module (NOT the frozen FaceNet, NOT the
margin head unless you want it included — say which in the caption).

Then:  python count_params.py
It prints one line per architecture.
"""
import importlib, yaml, sys

# A resolved config from any leaf gives the exact kwargs you trained with.
RESOLVED = "./runs_all/vggface2/admit/djscc_and_R1_6_pp03/config.resolved.yaml"

def build_codec(arch_name, kwargs):
    # ---------------------------------------------------------------
    # EDIT THIS so it returns your codec module for the given arch.
    # Example shapes — replace with your real import + factory:
    #
    #   from models import build_model            # <- your module/function
    #   return build_model(arch_name, **kwargs)
    #
    # or if you have per-arch classes:
    #   from models import DJSCC, ADJSCC, SwinJSCC
    #   return {'djscc':DJSCC,'adjscc':ADJSCC,'swinjscc':SwinJSCC}[arch_name](**kwargs)
    # ---------------------------------------------------------------
    raise NotImplementedError("point build_codec() at your model factory")

def main():
    cfg = yaml.safe_load(open(RESOLVED))
    kwargs = cfg["arch"]["kwargs"]          # hidden,latent,feat,dim,depth,heads,ws,patch,sym
    print(f"# kwargs used: {kwargs}")
    for arch in ["djscc", "adjscc", "swinjscc"]:
        codec = build_codec(arch, kwargs)
        n = sum(p.numel() for p in codec.parameters() if p.requires_grad)
        print(f"{arch:10s}  trainable_params = {n:,}")

if __name__ == "__main__":
    main()
