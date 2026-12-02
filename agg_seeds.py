#!/usr/bin/env python3
"""
3.3 — Aggregate the central metrics across seeds into mean +/- 95% CI.

Reads the openset block of results.json from several seed runs and groups by
<dataset>/<mode>/<tag>. Exact against your JSON schema (no code of yours needed).

Usage:
    python agg_seeds.py OUT.csv  ROOT_seed0  ROOT_seed1  ROOT_seed2 ...
where each ROOT is the directory that contains <ds>/<mode>/<tag>/results.json
(e.g. ./runs_all_s0, ./runs_all_s1, ...).

Only the central leaves are aggregated by default (AND base + adapt, clean, and the
single-factor controls at R1_6_pp03); edit KEEP to change that.
"""
import json, os, sys, glob, math, statistics as st

METRICS = ["TAR","watchlist_detection","unknown_rejection",
           "asr","asr_admit","fa_face_only","fa_chan_only","conjunction_margin"]

def keep(tag):
    base = ("_R1_6_pp03")
    return tag.endswith("_and_R1_6_pp03") or tag.endswith("_and_R1_6_pp03_adapt") \
        or tag.endswith("_clean_R1_6_pp03") or tag.endswith("_input_only_R1_6_pp03") \
        or tag.endswith("_channel_only_R1_6_pp03")

def ci95(xs):
    n = len(xs)
    if n < 2: return 0.0
    sd = st.stdev(xs)
    # t_{.975, n-1} for small n; fall back table
    tt = {2:12.706,3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,8:2.365}.get(n, 1.96)
    return tt * sd / math.sqrt(n)

def main():
    out = sys.argv[1]; roots = sys.argv[2:]
    if not roots:
        print(__doc__); sys.exit(1)
    groups = {}  # (ds,mode,tag) -> {metric: [vals]}
    for r in roots:
        for rp in glob.glob(os.path.join(r, "*", "*", "*", "results.json")):
            rel = os.path.relpath(rp, r).split(os.sep)   # ds, mode, tag, results.json
            ds, mode, tag = rel[0], rel[1], rel[2]
            if not keep(tag): continue
            o = json.load(open(rp)).get("openset", {})
            g = groups.setdefault((ds,mode,tag), {m: [] for m in METRICS})
            for m in METRICS:
                if m in o and o[m] is not None: g[m].append(float(o[m]))
    cols = ["dataset","mode","tag","n"] + sum(([f"{m}_mean", f"{m}_ci95"] for m in METRICS), [])
    rows = []
    for (ds,mode,tag), g in sorted(groups.items()):
        n = max(len(v) for v in g.values()) if g else 0
        cells = [ds, mode, tag, str(n)]
        for m in METRICS:
            xs = g[m]
            cells += [f"{st.mean(xs):.4f}" if xs else "", f"{ci95(xs):.4f}" if xs else ""]
        rows.append(cells)
    with open(out, "w") as f:
        f.write(",".join(cols)+"\n")
        for cells in rows: f.write(",".join(cells)+"\n")
    print(f"wrote {out}: {len(rows)} groups from {len(roots)} seeds")
    # quick console view of the headline numbers
    for cells in rows:
        d = dict(zip(cols, cells))
        print(f"{d['dataset']:9s} {d['mode']:5s} {d['tag']:28s} n={d['n']}  "
              f"asr={d['asr_mean']}±{d['asr_ci95']}  admit={d['asr_admit_mean']}±{d['asr_admit_ci95']}  "
              f"margin={d['conjunction_margin_mean']}±{d['conjunction_margin_ci95']}")

if __name__ == "__main__":
    main()
