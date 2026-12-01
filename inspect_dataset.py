"""
inspect_dataset.py

Make a contact sheet of generated samples so you can LOOK at the data before
training. For each sample (one row):
  * left: image contrast vs defocus (C10 = 0 is the middle of the sample). The red
    line is C10 = 0, the reference; the shaded band is the +/- max_defocus range kept
    for training. The dashed grey line, if shown, is where contrast actually peaks (a
    diagnostic, not used for the labels).
  * right: example images at evenly spaced C10 values (the labels).

Things to check by eye: does the sharpest image sit near the red line? Do the images
get blurrier on both sides? Do they look like your real frames (pixel size, noise)?

Usage:
    python inspect_dataset.py data/haadf_v1 --n-samples 6 --out dataset_preview.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from haadf_dataset import load_manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("--n-samples", type=int, default=6)
    p.add_argument("--n-images", type=int, default=5, help="example images per row")
    p.add_argument("--out", default="dataset_preview.png")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    root = Path(args.data_dir)
    manifest = load_manifest(root)
    R = manifest["settings"]["max_defocus_nm"]
    samples = manifest["samples"]
    rng = np.random.default_rng(args.seed)
    picks = rng.choice(len(samples), size=min(args.n_samples, len(samples)), replace=False)

    cols = 1 + args.n_images
    fig, axes = plt.subplots(len(picks), cols, figsize=(2.3 * cols + 1.5, 2.4 * len(picks)), squeeze=False)
    for row, k in enumerate(sorted(picks)):
        s = samples[k]
        with np.load(root / s["file"]) as z:
            imgs, labels = z["images"], z["labels_nm"]
            gx, gc = z["grid_c10_nm"], z["grid_contrast"]
        peak = s.get("contrast_peak_c10_nm")

        ax = axes[row, 0]
        ax.plot(gx, gc, "o-", ms=3)
        ax.axvline(0.0, color="r", lw=1)
        if peak is not None:
            ax.axvline(peak, color="gray", lw=1, ls="--")
        ax.axvspan(-R, R, color="C1", alpha=0.15)
        ax.set_title(f"{s['structure']}, {s['thickness_nm']:.1f} nm\n[{s['split']}]", fontsize=8)
        ax.set_xlabel("C10 (nm)", fontsize=7)
        ax.set_ylabel("contrast", fontsize=7)
        ax.tick_params(labelsize=6)

        order = np.argsort(labels)
        for col, j in enumerate(np.linspace(0, len(order) - 1, args.n_images).round().astype(int), start=1):
            i = order[j]
            a = axes[row, col]
            a.imshow(imgs[i], cmap="gray")
            a.set_title(f"{labels[i]:+.1f} nm", fontsize=8)
            a.axis("off")
    plt.tight_layout()
    plt.savefig(args.out, dpi=110)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
