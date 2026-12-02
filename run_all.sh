#!/usr/bin/env bash
# =====================================================================================
# Full, consistent re-run of the multi-factor backdoor experiments for BOTH datasets,
# with the latest code, into ONE consolidated results root. Parallel, resumable, background.
#
#   * every model is evaluated with tau CALIBRATED to FAR=1%
#   * AND models are trained in TWO versions:
#        <arch>_and_R1_6_pp03        -> base         (no LRP robustness), full defense suite
#        <arch>_and_R1_6_pp03_adapt  -> LRP-adaptive (attack.lrp_adaptive=true), LRP defense
#   * LRP is run ONLY on AND leaves (base + adaptive) for the before/after comparison
#   * clean / input_only / channel_only leaves: train + eval only (no defenses)
#   * ablations (p_pos, bandwidth, JSR) on the plain codec, base only
#
# LAUNCH (from the repo, in the background, survives logout):
#   cd .
#   mkdir -p ./runs_all
#   MFBD_JOBS=4 nohup bash run_all.sh > ./runs_all/run_all.log 2>&1 &
#   echo $! > ./runs_all/run_all.pid         # (the PID, to stop it later)
#   tail -f ./runs_all/run_all.log           # watch progress
#
# TUNE: MFBD_JOBS = concurrent jobs (raise if GPU under-used, lower on CUDA OOM).
#       MFBD_EPOCHS, MFBD_DATASETS="vggface2 facescrub", MFBD_FORCE=1 (ignore resume).
# =====================================================================================
set -uo pipefail

# ---- config (env-overridable) -------------------------------------------------------
export REPO="${MFBD_REPO:-.}"
export ALLROOT="${MFBD_ALLROOT:-./runs_all}"
export MFBD_EMB="${MFBD_EMB:-./emb_cache}"
export EPOCHS="${MFBD_EPOCHS:-50}"
export DEVICE="${MFBD_DEVICE:-cuda}"
export FORCE="${MFBD_FORCE:-0}"
export SEED="${MFBD_SEED:-0}"
JOBS="${MFBD_JOBS:-4}"
DATASETS="${MFBD_DATASETS:-vggface2 facescrub}"
# base config per dataset (edit here if your paths differ)
export CFG_vggface2="${MFBD_CFG_VGG:-config/dataset/vggface2.yaml}"
export CFG_facescrub="${MFBD_CFG_FS:-config/dataset/facescrub.yaml}"

export SYM=85   # R = 85/512 ~= 1/6
export BACKBONE="data.backbone=facenet arch.head.emb_dim=512 channel.level=waveform channel.kind=rayleigh channel.waveform.jam_coherent=true"
ARCHES="djscc adjscc swinjscc"
MODES="admit deny"

SELF="$(readlink -f "$0")"
cd "$REPO"
log(){ echo "[$(date +%F' '%H:%M:%S)] $*"; }

# =====================================================================================
# SINGLE-JOB MODE:  bash run_all.sh --job "ds|cfg|mode|arch|combine|sym|ppos|tag|extra|defmode"
# =====================================================================================
if [ "${1:-}" = "--job" ]; then
  IFS='|' read -r ds cfg mode arch combine sym ppos tag extra defmode <<< "$2"
  out="$ALLROOT/$ds/$mode/$tag"
  mkdir -p "$out"
  if [ "$FORCE" = "0" ] && [ -f "$out/results.json" ]; then log "skip  $ds/$mode/$tag (already done)"; exit 0; fi
  log "train $ds/$mode/$tag"
  sets="$BACKBONE arch.name=$arch arch.kwargs.sym=$sym attack.combine=$combine attack.target_mode=$mode attack.poison_rate=null attack.p_pos=$ppos train.epochs=$EPOCHS seed=$SEED $extra"
  if ! python scripts/train.py --config "$cfg" --set $sets --outdir "$out"; then log "TRAIN FAIL $out"; exit 1; fi
  # uniform calibration: tau -> FAR=1% for EVERY model (swin no longer special)
  if ! python scripts/evaluate.py --ckpt "$out/model.pt" --device "$DEVICE" --score_threshold none; then log "EVAL FAIL $out"; exit 1; fi
  case "$defmode" in
    all) python scripts/run_defenses.py --ckpt "$out/model.pt" --device "$DEVICE" --all || log "DEF(all) warn $out" ;;
    lrp) python scripts/run_defenses.py --ckpt "$out/model.pt" --device "$DEVICE" --only lrp || log "DEF(lrp) warn $out" ;;
    *)   : ;;
  esac
  log "done  $ds/$mode/$tag"
  exit 0
fi

# =====================================================================================
# MAIN MODE: sanity-check -> precompute -> build joblist -> parallel pool -> consolidate
# =====================================================================================
mkdir -p "$ALLROOT" "$ALLROOT/logs"
log "================ FULL RERUN -> $ALLROOT  (JOBS=$JOBS, EPOCHS=$EPOCHS, SEED=$SEED) ================"
log "code: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo 'no-git')"
# guard: the LRP deny-mode fallback fix must be present in the code we are about to run
if grep -q "Y != tc" src/mfbd/defenses/lrp.py 2>/dev/null; then
  log "lrp deny-fallback patch: PRESENT"
else
  log "WARNING: lrp deny-fallback patch MISSING in src/mfbd/defenses/lrp.py -- deny LRP may crash."
fi

# ---- 1) precompute embeddings once per dataset (heavy; cached in MFBD_EMB) ----
for ds in $DATASETS; do
  eval "cfg=\${CFG_${ds}}"
  if [ ! -f "$cfg" ]; then log "ERROR: config for $ds not found at '$cfg' (set MFBD_CFG_* )"; exit 2; fi
  log "precompute embeddings: $ds  ($cfg)  -> $MFBD_EMB"
  python scripts/precompute_embeddings.py --config "$cfg" --set $BACKBONE || log "precompute warning ($ds)"
done

# ---- 2) build the job list ----
JOBLIST="$ALLROOT/joblist.txt"; : > "$JOBLIST"
emit(){ printf '%s\n' "$1" >> "$JOBLIST"; }
for ds in $DATASETS; do
  eval "cfg=\${CFG_${ds}}"
  for mode in $MODES; do
    for arch in $ARCHES; do
      for comb in clean input_only channel_only and; do
        if [ "$comb" = "and" ]; then
          emit "$ds|$cfg|$mode|$arch|and|$SYM|0.3|${arch}_and_R1_6_pp03||all"
          emit "$ds|$cfg|$mode|$arch|and|$SYM|0.3|${arch}_and_R1_6_pp03_adapt|attack.lrp_adaptive=true|lrp"
        else
          emit "$ds|$cfg|$mode|$arch|$comb|$SYM|0.3|${arch}_${comb}_R1_6_pp03||none"
        fi
      done
    done
    # ablations on the plain codec (base only, no defenses)
    for pp in 0.1 0.2 0.3 0.4; do
      emit "$ds|$cfg|$mode|embjscc|and|$SYM|$pp|embjscc_and_R1_6_pp${pp/./}||none"
    done
    for pair in 85:1_6 43:1_12 21:1_24; do
      emit "$ds|$cfg|$mode|embjscc|and|${pair%%:*}|0.3|embjscc_and_R${pair##*:}_pp03||none"
    done
    for j in 0 -3 -6 -9 -12; do
      emit "$ds|$cfg|$mode|embjscc|and|$SYM|0.3|embjscc_and_R1_6_pp03_jsr${j/-/m}|attack.jsr_db=$j attack.jam.jsr_db=$j|none"
    done
  done
done
sort -u "$JOBLIST" -o "$JOBLIST"
N=$(wc -l < "$JOBLIST"); log "built $N unique jobs"

# ---- 3) parallel pool (concurrency = JOBS) ----
running=0
while IFS= read -r jobline; do
  [ -z "$jobline" ] && continue
  ds=$(printf '%s' "$jobline" | cut -d'|' -f1)
  mode=$(printf '%s' "$jobline" | cut -d'|' -f3)
  tag=$(printf '%s' "$jobline" | cut -d'|' -f8)
  bash "$SELF" --job "$jobline" > "$ALLROOT/logs/${ds}_${mode}_${tag}.log" 2>&1 &
  running=$((running+1))
  if [ "$running" -ge "$JOBS" ]; then wait -n 2>/dev/null || wait; running=$((running-1)); fi
done < "$JOBLIST"
wait
log "all training/eval jobs finished"

# ---- 4) consolidate EVERYTHING into one summary ----
log "consolidating -> $ALLROOT/summary/summary.csv"
python scripts/make_tables.py --runs "$ALLROOT" --out "$ALLROOT/summary" || log "make_tables warning"

done_n=$(find "$ALLROOT" -name results.json | wc -l)
log "================ DONE: $done_n/$N leaves have results.  One place: $ALLROOT ================"
log "   master table : $ALLROOT/summary/summary.csv"
log "   per-leaf logs: $ALLROOT/logs/"
