#!/usr/bin/env python
"""Evaluate a checkpoint: quadrant table + SNR/JSR sweeps -> results.json."""
import argparse

import _bootstrap  # noqa: F401
from mfbd.engine import run_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--score_threshold", default="keep")
    args = ap.parse_args()
    out = args.out or args.ckpt.replace("model.pt", "results.json")
    st = args.score_threshold
    if st != "keep":
        st = None if st.lower() in ("none","calibrate","auto") else float(st)
    res = run_eval(args.ckpt, device=args.device, out_json=out, score_threshold=st)
    if "openset" in res:
        q = res["openset"]
        print(f"TAR={q['TAR']:.3f}  unknown_rejection={q['unknown_rejection']:.3f}  "
              f"watchlist_detection={q['watchlist_detection']:.3f}  ASR={q['asr']:.3f}  "
              f"FA(face-only)={q['fa_face_only']:.3f}  FA(chan-only)={q['fa_chan_only']:.3f}  "
              f"margin={q['conjunction_margin']:.3f}")
    else:
        q = res["quadrant"]
        print(f"clean={q['clean_acc']:.3f}  ASR={q['asr']:.3f}  "
              f"FA(face-only)={q['fa_face_only']:.3f}  FA(chan-only)={q['fa_chan_only']:.3f}  "
              f"conjunction_margin={q['conjunction_margin']:.3f}")


if __name__ == "__main__":
    main()
