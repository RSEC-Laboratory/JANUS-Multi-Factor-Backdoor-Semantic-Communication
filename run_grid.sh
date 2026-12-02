#!/bin/bash
# Run an image_teacher grid on a multi-GPU machine with N-way parallelism.
#   MFBD_DATA=./data/vggface2 MFBD_EMB=./emb_vgg \
#     nohup bash run_grid.sh experiments/grid_vggface2.txt 16 > vgg.log 2>&1 &
# Each grid line is "CONFIG<TAB>SETS<TAB>DEFENSES": SETS -> train.py --set; DEFENSES (optional)
# -> run_defenses.py ("" = all compatible; "--only ..." = subset; "SKIP" = skip defenses).
set -uo pipefail
GRID="${1:?usage: run_grid.sh GRID.txt [N_PARALLEL]}"; JOBS="${2:-1}"
: "${MFBD_DATA:?set MFBD_DATA}"; MFBD_EMB="${MFBD_EMB:-$PWD/emb_cache}"
# image_teacher pipeline: REAL image codec + FaceNet as a TRAINING-ONLY teacher (distillation reads
# the precomputed MFBD_EMB cache -> FaceNet is never instantiated here). recon_weight=0 drops the
# legacy feature-domain reconstruction term. The precompute pass MUST have filled BOTH caches first
# (aligned images + teacher embeddings; see HOW_TO_RUN step 4 / scripts/precompute_embeddings.py):
# require_cache is ON by default in image_teacher, so a missing cache RAISES rather than running
# MTCNN/FaceNet live. num_workers is capped so JOBS x workers stays under the box's CPU count
# (default 4 x 16-way = 64 <= 128 CPUs); override with MFBD_NWORKERS.
EXTRA="data.root=$MFBD_DATA data.emb_cache_dir=$MFBD_EMB arch.pipeline=none data.backbone=facenet \
attack.distill_weight=0 attack.recon_weight=0 train.eval_every=10 train.batch_size=128 \
train.num_workers=${MFBD_NWORKERS:-4}"
mkdir -p logs; TOTAL=$(wc -l < "$GRID")
echo "grid=$GRID jobs=$TOTAL parallel=$JOBS data=$MFBD_DATA emb=$MFBD_EMB"
run_one(){ local line="$1" idx="$2" cfg sets defs outdir gpu
  cfg=$(printf '%s' "$line"|cut -f1); sets=$(printf '%s' "$line"|cut -f2); defs=$(printf '%s' "$line"|cut -f3)
  outdir=$(printf '%s' "$sets"|tr ' ' '\n'|grep '^outdir='|cut -d= -f2)
  if [ -f "$outdir/results.json" ]; then echo "[$idx/$TOTAL] SKIP $outdir"; return 0; fi
  # pin each job to one GPU, round-robin over the visible devices (default 8)
  gpu=$(( (idx - 1) % ${MFBD_NGPU:-8} ))
  echo "[$idx/$TOTAL] RUN gpu$gpu $outdir"
  { CUDA_VISIBLE_DEVICES=$gpu python scripts/train.py --config "$cfg" --set $sets $EXTRA \
    && CUDA_VISIBLE_DEVICES=$gpu python scripts/evaluate.py --ckpt "$outdir/model.pt" \
    && { if [ "$defs" = "SKIP" ]; then echo "defenses skipped"; \
         else CUDA_VISIBLE_DEVICES=$gpu python scripts/run_defenses.py --ckpt "$outdir/model.pt" $defs; fi; } \
    && echo "[$idx/$TOTAL] DONE $outdir" || echo "[$idx/$TOTAL] FAIL $outdir"; } > "logs/${LOGTAG:-job}_${idx}.log" 2>&1; }
export -f run_one; export EXTRA TOTAL MFBD_NGPU LOGTAG
i=0; while IFS= read -r line; do [ -z "$line" ] && continue; i=$((i+1))
  if [ "$JOBS" -le 1 ]; then run_one "$line" "$i"
  else run_one "$line" "$i" & while [ "$(jobs -r|wc -l)" -ge "$JOBS" ]; do wait -n; done; fi
done < "$GRID"; wait; echo "ALL DONE -> results in runs/<dataset>/<mode>/<jammer>/<tag>/results.json"
