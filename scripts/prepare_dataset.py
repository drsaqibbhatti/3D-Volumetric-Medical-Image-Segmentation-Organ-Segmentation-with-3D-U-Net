"""Prepare a Medical Segmentation Decathlon style dataset.

This script does not download data. It validates the expected folder layout and can create
train/validation split folders using symlinks or file copies.
"""
import argparse
import random
import shutil
from pathlib import Path


def link_or_copy(src: Path, dst: Path, copy: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking")
    args = parser.parse_args()

    root = Path(args.dataset_root)
    out = Path(args.output_root)
    img_dir = root / "imagesTr"
    lbl_dir = root / "labelsTr"
    images = sorted(img_dir.glob("*.nii*"))
    if not images:
        raise ValueError(f"No training images found in {img_dir}")

    random.seed(args.seed)
    random.shuffle(images)
    n_val = max(1, int(len(images) * args.val_ratio))
    val = set(images[:n_val])

    for img in images:
        split = "Val" if img in val else "Tr"
        label = lbl_dir / img.name
        if not label.exists():
            print(f"Warning: missing label for {img.name}")
            continue
        link_or_copy(img, out / f"images{split}" / img.name, args.copy)
        link_or_copy(label, out / f"labels{split}" / img.name, args.copy)

    print(f"Prepared dataset at {out}")
    print(f"Train cases: {len(images) - n_val}, Val cases: {n_val}")


if __name__ == "__main__":
    main()
