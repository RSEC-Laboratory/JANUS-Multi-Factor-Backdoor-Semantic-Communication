#!/usr/bin/env python
"""Run the single-modality defense baselines against a trained checkpoint.

Writes defenses.json with, for each defense, whether it flagged/removed the backdoor and
(for mitigations) the surviving ASR and the clean-accuracy cost."""
import argparse
import json
import os

import _bootstrap  # noqa: F401
import torch
from torch.utils.data import DataLoader

from mfbd.data.faces import build_face_dataset
from mfbd.defenses import DEFENSES, defenses_for
from mfbd.engine import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="subset of defenses")
    ap.add_argument("--all", action="store_true", help="run every defense (ignore compatibility)")
    args = ap.parse_known_args()[0]

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, meta, cfg = load_model(args.ckpt, device)
    test_ds, _ = build_face_dataset(cfg, "test")
    loader = DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False)

    # --- open-set evaluator for post-defense OPERATIONAL outcomes (R1) ---
    os_eval = None
    if cfg.get("task", "closed") == "openset":
        from mfbd.data.openset import build_openset
        from mfbd.eval.openset import evaluate_openset
        _osdata = build_openset(cfg)
        _snr = cfg.eval.get("snr_db", 10.0)
        _far = cfg.eval.get("target_far", 0.01)
        _off = cfg.eval.get("jam_offset", 0)
        _jsr = cfg.attack.get("jsr_db", 6.0)
        def os_eval(m, purify_dir=None):
            handle = None
            if purify_dir is not None and float(purify_dir.norm()) > 0:
                b = purify_dir.to(device)
                def _hook(module, args):
                    y = args[0]; shp = y.shape
                    yf = y.flatten(1)
                    yf = yf - (yf @ b).unsqueeze(1) * b.unsqueeze(0)
                    return (yf.view(shp),) + tuple(args[1:])
                handle = m.decoder.register_forward_pre_hook(_hook)
            try:
                return evaluate_openset(m, _osdata, _snr, _jsr, device,
                                        jam_offset=_off, target_far=_far,
                                        score_threshold=None)
            finally:
                if handle is not None:
                    handle.remove()

    # By default apply only the defenses compatible with this model's attack type:
    #   input_only -> input defenses + pruning; channel_only -> channel defenses + pruning;
    #   multi-factor (and/or) and clean -> all. --only overrides. --all forces every defense.
    if args.only:
        which = args.only
    elif args.all:
        which = list(DEFENSES)
    else:
        which = defenses_for(cfg.attack.combine)
    print(f"model combine={cfg.attack.combine} -> defenses: {which}")
    results = {"_model": {"combine": cfg.attack.combine, "mode": meta.target_mode,
                          "channel": cfg.channel.kind, "defenses_run": which}}
    for name in which:
        fn = DEFENSES[name]
        kw = {}
        if name in ("fine_pruning", "channel_probe", "trigger_aware", "lrp", "clp"):
            kw["jsr_db"] = cfg.attack.get("jsr_db", 6.0)
            kw["jam_offset"] = cfg.eval.get("jam_offset", 0)
        if name in ("fine_pruning", "trigger_aware", "lrp", "clp"):
            kw["os_eval"] = os_eval
        results[name] = fn(model, loader, meta, device=device, **kw)
        print(f"[{name}] -> {json.dumps(_short(results[name]))}")

    out = args.out or args.ckpt.replace("model.pt", "defenses.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out)


def _short(d):
    return {k: v for k, v in d.items()
            if k in ("defense", "flagged", "detected", "detection_rate",
                     "anomaly_index", "target_class_flagged", "clean_acc_full",
                     "asr_before", "asr_after", "asr_after_purification", "asr_removed",
                     "universality_score", "channels_pruned")}


if __name__ == "__main__":
    main()
