#!/usr/bin/env bash
# DEPRECATED. This script drove the feature-domain ($BACKBONE / run_all.sh / agg_seeds.py) path,
# which puts FaceNet in the TEST pipeline. Use the staged driver below instead.
#
# Staged, seed-by-seed driver (full grid, 3 seeds, one at a time):
#
#   python experiments/gen_grid.py config/dataset/vggface2.yaml  --seeds 3
#   python experiments/gen_grid.py config/dataset/facescrub.yaml --seeds 3
#   bash scripts/run_staged.sh 0      # seed 0, both datasets, all leaves; inspect summary_seed0.md
#   bash scripts/run_staged.sh 1      # then seed 1
#   bash scripts/run_staged.sh 2      # then seed 2
#   python scripts/make_tables.py --runs runs --out runs/summary   # 3-seed mean +/- 95% CI
#
# See HOW_TO_RUN.md -> "Staged 3-seed run".
echo "run_seeds.sh is DEPRECATED (legacy feature-domain path). Use scripts/run_staged.sh <seed>." >&2
echo "See HOW_TO_RUN.md -> 'Staged 3-seed run'." >&2
exit 2
