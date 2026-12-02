#!/usr/bin/env python3
"""
3.4 — Clean-model detector false-positive baseline.

After you run the SAME defense stage on the *_clean_* leaves (so each has defenses.json),
this compares clean vs backdoored detector statistics side by side. Exact against your
defenses.json schema; no code of yours needed.

Usage:
    python clean_nc_baseline.py  ./runs_all  OUT.csv
Expects, for each ds in {vggface2,facescrub} and mode in {admit,deny}:
    <base>/<ds>/<mode>/<arch>_clean_R1_6_pp03/defenses.json   (NEW — must be produced)
    <base>/<ds>/<mode>/<arch>_and_R1_6_pp03/defenses.json     (already exists)
Reports Neural-Cleanse anomaly index + flag, STRIP detection rate, and AC target-flag,
for clean and backdoored, so you can state the false-positive rate on clean models.
"""
import json, os, sys

ARCHS = ["djscc","adjscc","swinjscc"]

def grab(path):
    if not os.path.exists(path): return None
    d = json.load(open(path))
    nc = d.get("neural_cleanse", {}); strip = d.get("strip", {}); ac = d.get("activation_clustering", {})
    return dict(
        nc_anom = nc.get("anomaly_index"),
        nc_flag = bool(nc.get("flagged")),
        nc_id   = bool(nc.get("correctly_identified_target")),
        strip   = strip.get("detection_rate"),
        ac_flag = bool(ac.get("target_class_flagged")),
    )

def main():
    base, out = sys.argv[1], sys.argv[2]
    rows = []
    fp = {"nc":0, "n":0}   # clean false-positive tally for Neural Cleanse
    for ds in ["vggface2","facescrub"]:
        for mode in ["admit","deny"]:
            for arch in ARCHS:
                c = grab(f"{base}/{ds}/{mode}/{arch}_clean_R1_6_pp03/defenses.json")
                b = grab(f"{base}/{ds}/{mode}/{arch}_and_R1_6_pp03/defenses.json")
                if c is None:  # clean defense not run yet
                    continue
                fp["n"] += 1; fp["nc"] += int(c["nc_flag"])
                def fmt(x): return "" if x is None else (f"{x:.3f}" if isinstance(x,float) else str(int(x)))
                rows.append([ds,mode,arch,
                             fmt(c["nc_anom"]),fmt(c["nc_flag"]),fmt(c["strip"]),fmt(c["ac_flag"]),
                             fmt(b["nc_anom"]) if b else "",fmt(b["nc_flag"]) if b else "",
                             fmt(b["strip"]) if b else "", fmt(b["ac_flag"]) if b else ""])
    cols = ["dataset","mode","arch",
            "clean_nc_anom","clean_nc_flag","clean_strip","clean_ac_flag",
            "bd_nc_anom","bd_nc_flag","bd_strip","bd_ac_flag"]
    with open(out,"w") as f:
        f.write(",".join(cols)+"\n")
        for r in rows: f.write(",".join(r)+"\n")
    if fp["n"]:
        print(f"Neural-Cleanse CLEAN-model false-positive rate: {fp['nc']}/{fp['n']} = {fp['nc']/fp['n']:.2f}")
    else:
        print("No clean-model defenses.json found yet — run the defense stage on the *_clean_* leaves first.")
    print(f"wrote {out}: {len(rows)} rows")

if __name__ == "__main__":
    main()
