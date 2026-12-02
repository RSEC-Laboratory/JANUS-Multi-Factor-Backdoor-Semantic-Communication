#!/usr/bin/env bash
# Staged, SEED-BY-SEED driver for the FULL image_teacher grid.
#
#   bash scripts/run_staged.sh 0     # trains+evals+defends seed 0 across BOTH datasets, ALL leaves
#   # inspect summary_seed0.md (via the :8080 tunnel), THEN:
#   bash scripts/run_staged.sh 1
#   bash scripts/run_staged.sh 2
#
# One seed at a time, both datasets SEQUENTIALLY (so the 8 GPUs are never oversubscribed across
# datasets), each dataset via run_grid.sh at 16-way (train -> eval -> defenses, blocking).
# It does NOT auto-start the next seed — you inspect the per-seed snapshot first.
#
# Env overrides: MFBD_REPO, MFBD_PARALLEL (default 16), MFBD_FAST=1 (use the _fast grids),
#   MFBD_DATASETS ("vggface2 facescrub"), and per-dataset MFBD_DATA_<ds> / MFBD_EMB_<ds>.
set -uo pipefail
SEED="${1:?usage: run_staged.sh <seed>}"
REPO="${MFBD_REPO:-$PWD}"; cd "$REPO"
JOBS="${MFBD_PARALLEL:-16}"
SUFFIX=""; [ "${MFBD_FAST:-0}" = "1" ] && SUFFIX="_fast"
DATASETS="${MFBD_DATASETS:-vggface2 facescrub}"

data_dir(){ case "$1" in
  vggface2)  echo "${MFBD_DATA_vggface2:-./data/vggface2}";;
  facescrub) echo "${MFBD_DATA_facescrub:-./data/facescrub_flat}";;
  *)         echo "${MFBD_DATA:-./data/$1}";;
esac; }
emb_dir(){ echo "./emb_$1"; }

for ds in $DATASETS; do
  GRID="experiments/grid_${ds}_s${SEED}${SUFFIX}.txt"
  if [ ! -f "$GRID" ]; then
    echo "MISSING $GRID -- generate it first: python experiments/gen_grid.py config/dataset/${ds}.yaml --seeds 3 ${MFBD_FAST:+--fast}"
    exit 1
  fi
  DD="$(data_dir "$ds")"; EE="$(emb_dir "$ds")"
  echo "==== SEED $SEED / dataset $ds -> $GRID (data=$DD emb=$EE, parallel=$JOBS) ===="
  MFBD_DATA="$DD" MFBD_EMB="$EE" bash run_grid.sh "$GRID" "$JOBS"
done

# per-seed snapshot (only this seed's leaves) -> summary_seed<seed>.md
SNAP="summary_seed${SEED}.md"
python scripts/make_tables.py --runs runs --seed "$SEED" --out "runs/summary_seed${SEED}" --out-md "$SNAP"

echo
echo "SEED ${SEED} COMPLETE — inspect ${SNAP} before launching the next."
echo "  (browse it via the :8080 tunnel, or: cat ${SNAP})"
echo "  next:  bash scripts/run_staged.sh $((SEED + 1))"
echo "  after all 3 seeds:  python scripts/make_tables.py --runs runs --out runs/summary   # 3-seed CIs"
