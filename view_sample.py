"""
view_sample.py - look at the images stored inside one sample file (sample_XXXXXX.npz).

    python view_sample.py data/srtio3_20nm/sample_000000.npz
    python view_sample.py data/srtio3_20nm/sample_000000.npz --each      # also one PNG per image

Writes <sample name>_images.png: every image in the sample, sorted by C10 and labelled with
its C10 (nm, 0 = middle of the sample; this is the label the network learns). Each image is
shown with its own contrast stretch, like the network's per-image normalisation.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz", help="path to a sample_XXXXXX.npz file")
    p.add_argument("--each", action="store_true", help="also save every image as its own PNG")
    p.add_argument("--out", default=None, help="output PNG (default: next to the sample file)")
    a = p.parse_args()

    path = Path(a.npz)
    with np.load(path) as z:
        meta = json.loads(str(z["meta_json"]))
        images, c10, offset = z["images"], z["c10_nm"], z["labels_nm"]

    print(f"{path.name}: {meta['structure']}, {meta['thickness_nm']} nm, {len(images)} images of "
          f"{images.shape[1]}x{images.shape[2]} px")

    order = np.argsort(c10)
    cols = min(4, len(images))
    rows = -(-len(images) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.9 * rows), squeeze=False,
                             layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    for k, i in enumerate(order):
        ax = axes.ravel()[k]
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"C10 {c10[i]:+.1f} nm", fontsize=9)
    fig.suptitle(f"{meta['structure']} {meta['thickness_nm']} nm   C10 = 0 is the middle of the sample",
                 fontsize=10)
    out = Path(a.out) if a.out else path.with_name(path.stem + "_images.png")
    fig.savefig(out, dpi=130)
    print("saved", out)

    if a.each:
        for i in order:
            f = path.with_name(f"{path.stem}_C10_{c10[i]:+.1f}nm.png")
            plt.imsave(f, images[i], cmap="gray")
        print(f"saved {len(images)} single-image PNGs next to the sample file")


if __name__ == "__main__":
    main()
