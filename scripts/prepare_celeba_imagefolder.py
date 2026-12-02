#!/usr/bin/env python
"""Arrange flat CelebA aligned images into identity folders for the ImageFolder loader.

This sidesteps torchvision's picky CelebA layout (and the Google-Drive download). You only
need the aligned JPGs (e.g. from Kaggle's `jessicali9530/celeba-dataset`) plus the small
`identity_CelebA.txt` (lines like: `000001.jpg 2880`).

    python scripts/prepare_celeba_imagefolder.py \
        --images  $SCRATCH/mfbd_data/celeba_raw/img_align_celeba \
        --identity $SCRATCH/mfbd_data/celeba_raw/identity_CelebA.txt \
        --out     $SCRATCH/mfbd_data/celeba_if

Produces  <out>/<identity>/<image>.jpg  as symlinks (no extra disk) by default; pass --copy
to copy the files instead. Then run with config/dataset/celeba_if.yaml and
MFBD_DATA=<out>.
"""
import argparse
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="dir directly containing the *.jpg files")
    ap.add_argument("--identity", required=True, help="identity_CelebA.txt")
    ap.add_argument("--out", required=True, help="output imagefolder root")
    ap.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    n = miss = 0
    with open(args.identity) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            fname, ident = parts
            src = os.path.join(args.images, fname)
            if not os.path.exists(src):
                miss += 1
                continue
            d = os.path.join(args.out, ident)
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, fname)
            if os.path.lexists(dst):
                continue
            if args.copy:
                shutil.copy2(src, dst)
            else:
                os.symlink(os.path.abspath(src), dst)
            n += 1
    ids = len([x for x in os.listdir(args.out) if os.path.isdir(os.path.join(args.out, x))])
    print(f"arranged {n} images into {ids} identity folders under {args.out} "
          f"(missing source files: {miss})")


if __name__ == "__main__":
    main()
