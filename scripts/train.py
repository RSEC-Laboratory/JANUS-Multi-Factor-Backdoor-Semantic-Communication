#!/usr/bin/env python
"""Train one JSCC task-oriented model with a (possibly multi-factor) backdoor.

Example:
    python scripts/train.py --config config/default.yaml \
        --set arch.name=adjscc attack.combine=and channel.kind=rayleigh \
        --outdir runs/adjscc_rayleigh_and
"""
import argparse

import _bootstrap  # noqa: F401
from mfbd.engine import train
from mfbd.utils.config import load_config, parse_cli_overrides, save_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, parse_cli_overrides(args.set))
    if args.outdir:
        cfg["outdir"] = args.outdir
    save_config(cfg, f"{cfg.get('outdir', 'runs/dev')}/config.resolved.yaml")
    train(cfg)


if __name__ == "__main__":
    main()
