#!/usr/bin/env python
"""Pre-stage face datasets on a LOGIN node (compute nodes have no internet).

    python scripts/download_data.py --name lfw   --root $SCRATCH/mfbd_data
    python scripts/download_data.py --name celeba --root $SCRATCH/mfbd_data

Then point ``data.root`` at that directory and run training with ``data.download=false``.
CelebA's torchvision mirror is often rate-limited; if it fails, download the official
archive manually into <root>/celeba/ and re-run (torchvision will find it).
"""
import argparse

import _bootstrap  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=["lfw", "celeba"])
    ap.add_argument("--root", required=True)
    args = ap.parse_args()

    import torchvision
    if args.name == "lfw":
        torchvision.datasets.LFWPeople(root=args.root, split="train", download=True)
        torchvision.datasets.LFWPeople(root=args.root, split="test", download=True)
    elif args.name == "celeba":
        for sp in ("train", "valid", "test"):
            torchvision.datasets.CelebA(root=args.root, split=sp,
                                        target_type="identity", download=True)
    print(f"{args.name} staged under {args.root}")


if __name__ == "__main__":
    main()
