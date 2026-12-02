#!/usr/bin/env bash
set -uo pipefail
REPO="${MFBD_REPO:-.}"; cd "$REPO"
ROOT="${MFBD_ROOT:-./runs_all}"
DEVICE="${MFBD_DEVICE:-cuda}"
JOBS="${MFBD_JOBS:-3}"
COMBS="${MFBD_COMBS:-clean}"
mkdir -p "$ROOT/logs"
running=0
for ds in vggface2 facescrub; do
  for mode in admit deny; do
    for arch in djscc adjscc swinjscc; do
      for comb in $COMBS; do
        ck="$ROOT/$ds/$mode/${arch}_${comb}_R1_6_pp03/model.pt"
        if [ ! -f "$ck" ]; then echo "MISSING $ck (skip)"; continue; fi
        ( echo "[def] $ds/$mode/${arch}_${comb}"
          python scripts/run_defenses.py --ckpt "$ck" --device "$DEVICE" --all \
            > "$ROOT/logs/def_${ds}_${mode}_${arch}_${comb}.log" 2>&1 \
            || echo "DEF warn $ck" ) &
        running=$((running+1))
        [ "$running" -ge "$JOBS" ] && { wait -n 2>/dev/null || wait; running=$((running-1)); }
      done
    done
  done
done
wait
echo "defenses done on $ROOT"
