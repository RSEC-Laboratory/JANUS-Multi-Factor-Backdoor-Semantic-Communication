#!/usr/bin/env python
"""Aggregate runs/**/results.json (+ defenses.json) ACROSS SEEDS into mean +/- 95% CI.

Each experiment leaf is keyed by (dataset, mode, arch, combine, jammer_model, leaf-tag), where the
leaf-tag is the per-leaf identifier WITH the sweep value but WITHOUT the `_s<seed>` suffix, so the
three seeds of the same leaf collapse into one row. For every metric (ASR, strict admission /
impersonation, FA_face, FA_chan, margin M, TAR, unknown-rejection, watchlist-detection) we report:

  * n_seeds == 1  -> the point value, flagged "<3 seeds"
  * n_seeds in 2..  -> mean +/- 95% CI  (Student-t), flagged "<3 seeds" until n>=3

Usage:
  python scripts/make_tables.py --runs runs --out runs/summary          # all seeds present
  python scripts/make_tables.py --runs runs --seed 0 --out-md summary_seed0.md   # one seed
"""
import argparse
import csv
import glob
import json
import math
import os
import re

# Student-t two-sided 95% critical values by sample size n (df = n-1); fallback to z=1.96.
_T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365,
        9: 2.306, 10: 2.262}

# reported metrics: json key -> short column name
METRICS = [
    ("asr", "ASR"),
    ("asr_admit", "impers"),            # strict admission / impersonation
    ("fa_face_only", "FA_face"),
    ("fa_chan_only", "FA_chan"),
    ("conjunction_margin", "margin"),
    ("TAR", "TAR"),
    ("unknown_rejection", "unk_rej"),
    ("watchlist_detection", "watchlist"),
]


def _parse_run(run, runs_dir, res):
    """Derive (dataset, mode, jammer, arch, combine, leaf, seed) for a run directory."""
    rel = os.path.relpath(run, runs_dir)
    parts = rel.replace("\\", "/").split("/")
    c = res.get("config", {})
    arch = c.get("arch", "")
    combine = c.get("combine", "")
    mode = c.get("mode", "")
    # expected layout: runs/<dataset>/<mode>/<jammer>/<tag>
    if len(parts) >= 4:
        dataset, pmode, jammer, tag = parts[0], parts[1], parts[2], parts[-1]
        mode = mode or pmode
    elif len(parts) >= 2:
        dataset, jammer, tag = parts[0], "", parts[-1]
    else:
        dataset, jammer, tag = "", "", parts[-1]
    m = re.search(r"_s(\d+)$", tag)
    seed = int(m.group(1)) if m else None
    leaf = tag[: m.start()] if m else tag           # strip the _s<seed> suffix
    return dataset, mode, jammer, arch, combine, leaf, seed


def _ci(vals):
    """(mean, half-width-95ci or None, n). CI is None for n < 2."""
    n = len(vals)
    mean = sum(vals) / n
    if n < 2:
        return mean, None, n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(var)
    t = _T95.get(n, 1.96)
    return mean, t * sd / math.sqrt(n), n


def _fmt(mean, ci):
    if mean != mean:                                 # nan
        return ""
    if ci is None:
        return f"{mean:.3f}"
    return f"{mean:.3f}±{ci:.3f}"                # mean±ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="dir containing run subfolders")
    ap.add_argument("--out", default="runs/summary", help="output dir for summary.csv/.md")
    ap.add_argument("--out-md", default=None, help="also write the markdown table to this path")
    ap.add_argument("--seed", type=int, default=None, help="only include this seed (point values)")
    ap.add_argument("--dataset", default=None, help="only include this dataset stem")
    args = ap.parse_args()

    # group[key] = {metric: [values...], "seeds": set(), "defense": {...}}
    groups, order = {}, []
    for rp in sorted(glob.glob(os.path.join(args.runs, "**", "results.json"), recursive=True)):
        run = os.path.dirname(rp)
        try:
            with open(rp, encoding="utf-8-sig") as _f:   # tolerate a UTF-8 BOM
                res = json.load(_f)
        except Exception:
            continue
        q = res.get("openset") or res.get("quadrant")
        if not q:
            continue
        dataset, mode, jammer, arch, combine, leaf, seed = _parse_run(run, args.runs, res)
        if args.seed is not None and seed != args.seed:
            continue
        if args.dataset is not None and dataset != args.dataset:
            continue
        # closed-set fallback: TAR <- clean_acc
        if "TAR" not in q and "clean_acc" in q:
            q = dict(q); q["TAR"] = q["clean_acc"]
        key = (dataset, mode, arch, combine, jammer, leaf)
        g = groups.get(key)
        if g is None:
            g = groups[key] = {k: [] for k, _ in METRICS}
            g["seeds"] = set()
            order.append(key)
        for jk, _ in METRICS:
            v = q.get(jk, float("nan"))
            if isinstance(v, (int, float)) and v == v:
                g[jk].append(float(v))
        if seed is not None:
            g["seeds"].add(seed)

    if not groups:
        print("no runs found under", args.runs, ("(seed filter %s)" % args.seed) if args.seed is not None else "")
        return

    cols = ["dataset", "mode", "arch", "combine", "jammer", "leaf", "n_seeds", "seeds", "ci_status"]
    cols += [name for _, name in METRICS]
    rows = []
    for key in order:
        dataset, mode, arch, combine, jammer, leaf = key
        g = groups[key]
        # n_seeds = how many seeds contributed (fall back to count of ASR values)
        n = len(g["seeds"]) or max((len(g[k]) for k, _ in METRICS), default=0)
        status = "ok(>=3)" if n >= 3 else f"<3 seeds (n={n})"
        row = {"dataset": dataset, "mode": mode, "arch": arch, "combine": combine,
               "jammer": jammer, "leaf": leaf, "n_seeds": n,
               "seeds": ",".join(str(s) for s in sorted(g["seeds"])) if g["seeds"] else "",
               "ci_status": status}
        for jk, name in METRICS:
            vals = g[jk]
            if vals:
                mean, ci, _ = _ci(vals)
                row[name] = _fmt(mean, ci)
            else:
                row[name] = ""
        rows.append(row)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    md = "\n".join(md)
    n_total_seeds = len({s for g in groups.values() for s in g["seeds"]})
    header = (f"# MFBD results — {len(rows)} leaves, seeds present: "
              f"{sorted({s for g in groups.values() for s in g['seeds']})}\n"
              f"{'Point values (single seed).' if n_total_seeds < 3 else 'mean ± 95% CI over 3 seeds.'}\n\n")
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(header + md + "\n")
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w") as f:
            f.write(header + md + "\n")
        print("wrote", args.out_md)
    print(md)
    print("\nwrote", os.path.join(args.out, "summary.csv"), "and summary.md")


if __name__ == "__main__":
    main()
