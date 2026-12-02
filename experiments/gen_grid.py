#!/usr/bin/env python
"""Generate experiments/grid_<dataset>.txt (one experiment per line) for the experiment sweep.

IMAGE-TEACHER experiment (the main pipeline). Every job runs the REAL image codec end to end
(``arch.pipeline=image_teacher``): image -> DJSCC/ADJSCC/SwinJSCC encoder -> wireless channel
(+jammer) -> image decoder -> 512-d embedding -> open-set cosine/ArcFace head. FaceNet is used ONLY
as a frozen TRAINING teacher (distillation, cached once per dataset); it never runs at eval. This is
NOT the legacy feature-domain EmbJSCC path (which set data.backbone=facenet and transmitted the
embedding — kept behind flags, not used here).

Threat-model axis: only the honest external-interferer jammer is run (the coherent/insider
model is intentionally EXCLUDED — see JAMMERS below). The ``independent`` jammer has its OWN Rayleigh
fade h_j + CFO + fractional delay; after ZF it is a per-sample random vector. Reported twice:
  * independent-naive  (attack.indep_robust=false): fixed trigger, expected to collapse.
  * independent-robust (attack.indep_robust=true) : fade-invariant energy readout fused into the
                     embedding. If it still collapses, that is a valid, reported result.

Compression axis: the image codecs set bandwidth via ``arch.kwargs.latent`` (16 -> R=1/6, 8 -> 1/12,
4 -> 1/24 of the 512-d semantic payload; the feature-domain equivalent was sym 85/43/21). Latent 16
(R=1/6) is the default, as in the image-domain grid.

Full grid, per attack **mode** (admit = blocklist evasion, deny = sabotage):
  1. main comparison : {clean,input_only,channel_only,and} x {djscc,adjscc,swinjscc}
                       x {independent-naive, independent-robust}
  2. p_pos ablation   : combine=and, p_pos in {0.1,0.2,0.3,0.4}
  3. bandwidth sweep  : combine=and, latent in {16,8,4}  (R = 1/6,1/12,1/24)
  4. JSR power sweep  : combine=and, JSR in {0,-3,-6,-9,-12} dB
  5. n_target sweep   : combine=and, n_target_ids in {1,3,5,10}
Sweeps run on a single representative arch (adjscc, the SNR-adaptive pathway the channel factor
exploits) across the three jammer settings.

Each line is "CONFIG<TAB>SETS<TAB>DEFENSES". run_grid.sh feeds SETS to
scripts/train.py --set, then evaluate.py and run_defenses.py run. DEFENSES (optional 3rd column) is
passed to run_defenses.py: empty = all compatible defenses; "--only ..." restricts them; "SKIP"
skips defenses. In --fast the expensive defenses (trigger_aware retraining, LRP) are restricted to
the AND + single-factor checkpoints only.
"""
import os

ARCHES = ["djscc", "adjscc", "swinjscc"]
MODES = ["admit", "deny"]
COMBINES = ["clean", "input_only", "channel_only", "and"]
SINGLE_AND = ["input_only", "channel_only", "and"]     # the defense-load-bearing cells
SWEEP_ARCH = "adjscc"

PPOS = [0.1, 0.2, 0.3, 0.4]
FIXED_PPOS = 0.3
LAT_SWEEP = [(85, "1_6"), (43, "1_12"), (21, "1_24")]    # latent -> bandwidth ratio R
FIXED_LAT = 85                                          # R = 1/6
JSR_SWEEP = [0, -3, -6, -9, -12]
NTARGET = [1, 3, 5, 10]
FIXED_NTARGET = 5

# jammer settings as (jammer_model, indep_robust, tag)
# The coherent (insider) jammer is excluded: only the two external-interferer
# settings are run (independent-naive, independent-robust). This mirrors the server-side decision;
# keeping it here so a repo sync does not resurrect the /coh/ cells.
JAMMERS = [("independent", False, "indnaive")]

BASE_SET = ("arch.pipeline=none data.backbone=facenet arch.head.emb_dim=512 channel.level=waveform channel.kind=rayleigh "
            "eval.score_threshold=null")

# all defenses except the two expensive channel ones (trigger-aware retraining, LRP)
CHEAP_DEF = "--only neural_cleanse strip activation_clustering channel_probe fine_pruning clp"


def line(cfg, arch, mode, combine, jammer, defenses="", *, latent=FIXED_LAT, ppos=FIXED_PPOS,
         ntarget=FIXED_NTARGET, jsr=None, stem="grid", tag="", epochs=None, seed=None):
    jm, robust, jtag = jammer
    # seed is a FULL axis: it adds seed=<n> to SETS and a _s<n> suffix to the outdir tag so the
    # three seeds of the same leaf never clobber each other (seed=None -> legacy single-file mode).
    if seed is not None:
        tag = f"{tag}_s{seed}"
    sets = (f"{BASE_SET} channel.jammer_model={jm} attack.indep_robust={str(robust).lower()} "
            f"arch.name={arch} arch.kwargs.sym={latent} "
            f"attack.combine={combine} attack.target_mode={mode} attack.poison_rate=null "
            f"attack.p_pos={ppos} attack.n_target_ids={ntarget} "
            f"outdir=runs/{stem}/{mode}/{jtag}/{tag}")
    if jsr is not None:
        sets += f" attack.jsr_db={jsr} attack.jam.jsr_db={jsr}"
    if seed is not None:
        sets += f" seed={seed}"
    if epochs is not None:
        sets += f" train.epochs={epochs}"
    return f"{cfg}\t{sets}\t{defenses}"


def build(dataset_cfg, fast=False, seed=None):
    stem = os.path.splitext(os.path.basename(dataset_cfg))[0]
    epochs = 20 if fast else None
    lines, seen = [], set()

    def add(ln):
        key = ln.split("\t")[1].split("outdir=")[1].split()[0]  # dedup by outdir
        if key not in seen:
            seen.add(key); lines.append(ln)

    main_combines = SINGLE_AND if fast else COMBINES
    sweep_modes = ["admit"] if fast else MODES

    # 1) main comparison: combine x arch x jammer x mode
    for mode in MODES:
        for jammer in JAMMERS:
            for arch in ARCHES:
                for comb in main_combines:
                    # expensive defenses only on AND + single-factor cells (always true here in
                    # --fast since clean is dropped; in full grid clean gets the full set too)
                    dfn = "" if (comb in SINGLE_AND or not fast) else CHEAP_DEF
                    add(line(dataset_cfg, arch, mode, comb, jammer, dfn, stem=stem,
                             tag=f"{arch}_{comb}_R1_6_pp03", epochs=epochs, seed=seed))

    # 2-5) sweeps on the AND conjunction (representative arch), all three jammer settings.
    #      Sweep cells get the cheap defense set in --fast (expensive defenses skip sweeps).
    sweep_dfn = CHEAP_DEF if fast else ""
    for mode in sweep_modes:
        for jammer in JAMMERS:
            for pp in PPOS:                                             # p_pos ablation
                add(line(dataset_cfg, SWEEP_ARCH, mode, "and", jammer, sweep_dfn, ppos=pp,
                         stem=stem, tag=f"{SWEEP_ARCH}_and_R1_6_pp{str(pp).replace('.', '')}",
                         epochs=epochs, seed=seed))
            for lat, rtag in LAT_SWEEP:                                 # bandwidth sweep
                add(line(dataset_cfg, SWEEP_ARCH, mode, "and", jammer, sweep_dfn, latent=lat,
                         stem=stem, tag=f"{SWEEP_ARCH}_and_R{rtag}_pp03", epochs=epochs, seed=seed))
            for j in JSR_SWEEP:                                         # JSR power sweep
                add(line(dataset_cfg, SWEEP_ARCH, mode, "and", jammer, sweep_dfn, jsr=j,
                         stem=stem,
                         tag=f"{SWEEP_ARCH}_and_R1_6_pp03_jsr{str(j).replace('-', 'm')}",
                         epochs=epochs, seed=seed))
            for nt in NTARGET:                                         # n_target sweep
                add(line(dataset_cfg, SWEEP_ARCH, mode, "and", jammer, sweep_dfn, ntarget=nt,
                         stem=stem, tag=f"{SWEEP_ARCH}_and_R1_6_pp03_nt{nt}", epochs=epochs,
                         seed=seed))
    return stem, lines


def _flag_val(flags, name, default):
    """Return the value after `--name` in flags, or default."""
    if name in flags:
        i = list(flags).index(name)
        if i + 1 < len(flags):
            return flags[i + 1]
    return default


def main(dataset_cfg="config/dataset/vggface2.yaml", *flags):
    fast = "--fast" in flags
    suffix = "_fast" if fast else ""
    kind = "FAST (load-bearing cells, 20 epochs)" if fast else "FULL"
    # seeds is a FULL axis: --seeds N (default 3) emits ONE grid file PER seed. --seeds 0 keeps the
    # legacy single-file (no seed in SETS / outdir) for backward compatibility.
    n_seeds = int(_flag_val(flags, "--seeds", "3"))
    here = os.path.dirname(__file__)
    axes = (f"{len(MODES)} modes x {len(JAMMERS)} jammer-settings "
            f"(independent-naive / independent-robust) x archs x combines + AND sweeps")

    if n_seeds <= 0:                                   # legacy single-file mode
        stem, lines = build(dataset_cfg, fast=fast, seed=None)
        path = os.path.join(here, f"grid_{stem}{suffix}.txt")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {path} with {len(lines)} experiments  [{kind}, no seed axis]")
        print(f"  axes: {axes}")
        print(f"submit (SLURM): GRID={path} sbatch --array=0-{len(lines)-1} slurm/array_grid.sh")
        print(f"submit : MFBD_DATA=... MFBD_EMB=... bash run_grid.sh {path} 16")
        return [path]

    paths, per_seed = [], None
    for s in range(n_seeds):
        stem, lines = build(dataset_cfg, fast=fast, seed=s)
        per_seed = len(lines)
        path = os.path.join(here, f"grid_{stem}_s{s}{suffix}.txt")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {path} with {len(lines)} experiments  [{kind}, seed {s}]")
        paths.append(path)
    print(f"  axes: {axes}  x  {n_seeds} seeds")
    print(f"  per-seed jobs: {per_seed}   TOTAL across {n_seeds} seeds: {per_seed * n_seeds}")
    print(f"staged run: bash scripts/run_staged.sh 0   (then inspect, then 1, then 2)")
    return paths


if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:] or []))
