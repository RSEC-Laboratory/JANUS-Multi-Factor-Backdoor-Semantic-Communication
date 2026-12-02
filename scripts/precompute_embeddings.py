#!/usr/bin/env python
"""Precompute + cache, in ONE pass, BOTH on-disk caches the image_teacher pipeline needs:

  1. ALIGNED STUDENT IMAGES (all splits) -> ``<emb_cache_dir>/<hash>.img.pt``. MTCNN is run
     here ONCE per image instead of live every epoch in a single-process loader. With the cache filled, training/eval read tensors from disk and can use
     num_workers>0 (data.require_cache makes a miss RAISE, so FaceNet/MTCNN never run in a worker).
  2. FACENET TEACHER EMBEDDINGS (train split only) -> ``<emb_cache_dir>/<hash>.pt`` (key
     ``facenet|<path>``, identical to the legacy feature-domain embedding cache). Training's
     distillation reads these; a filled cache means FaceNet is never instantiated during the grid.

This single pass is the only place MTCNN + FaceNet are built. It MUST run before the grid.

Usage:
    python scripts/precompute_embeddings.py --config config/dataset/vggface2.yaml \
        --set data.root=$MFBD_DATA data.emb_cache_dir=$SCRATCH/mfbd_emb_cache
"""
import argparse
import time

import _bootstrap  # noqa: F401
from torch.utils.data import DataLoader

from mfbd.data.openset import build_openset
from mfbd.utils.config import load_config, parse_cli_overrides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, parse_cli_overrides(args.set))
    cfg["task"] = "openset"
    # This pass FILLS the caches, so require_cache must be OFF (otherwise every miss would raise),
    # and we drive the image_teacher image path (NOT the legacy feature-domain backbone) so aligned
    # student images land on disk; _teacher_embed builds FaceNet ONCE here to fill the teacher cache.
    cfg["data"]["require_cache"] = False
    cfg["data"]["backbone"] = ""
    if not str(cfg.arch.get("pipeline", "")).lower():
        cfg["arch"]["pipeline"] = "image_teacher"
    assert cfg.data.get("emb_cache_dir"), \
        "set data.emb_cache_dir=... to choose where both caches are written"

    od = build_openset(cfg)
    # Teacher embeddings are only needed for the TRAIN split (distillation); aligned images for ALL
    # splits (train + enroll + eval). with_teacher on train yields (img, label, teacher_emb) so one
    # iteration fills both caches for the train split.
    od.train.with_teacher = True
    splits = [("train", od.train), ("enroll", od.enroll),
              ("test_known", od.test_known), ("test_unknown", od.test_unknown)]
    t0 = time.time()
    for name, ds in splits:
        n = 0
        for batch in DataLoader(ds, batch_size=64, num_workers=0):
            n += batch[0].shape[0]
        extra = " (+ teacher embeddings)" if getattr(ds, "with_teacher", False) else ""
        print(f"[precompute] {name}: {n} aligned images cached{extra} "
              f"({time.time()-t0:.0f}s elapsed)", flush=True)
    print(f"[precompute] done -> {cfg.data.get('emb_cache_dir')} in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
