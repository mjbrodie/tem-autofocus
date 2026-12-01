"""
evaluate.py

Load a trained checkpoint and grade it on images it has NOT trained on.

    python evaluate.py --checkpoint focusnet.pt --data-dir data/haadf_v1 --split test
    python evaluate.py --checkpoint focusnet.pt --data-dir data/haadf_v1 --split test_unseen

Splits (made by generate_dataset.py, always per SAMPLE):
  test         samples never used for training or for choosing the best epoch
  test_unseen  entire structure types you held out with --holdout: the real test of
               whether the model generalises to specimens it has never seen

What you get:
  * MAE (mean absolute error, nm), RMSE, and the % of images within --tolerance-nm
  * the BASELINE MAE from always guessing 0 (a model that can't beat this learned nothing)
  * a per-structure table, because an average can hide a model that fails on one structure
  * a predicted-vs-true plot. Points on the dashed diagonal are perfect.
    (For a signed model, a cluster along the red dotted line y = -x is the
    over/under-focus sign-flip failure.)

The checkpoint remembers whether it was trained to predict the unsigned distance from
the reference C10 = 0 ("abs", the default) or the signed C10, and this script follows suit.
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from haadf_dataset import HAADFFolderDataset
from model import FocusNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="focusnet.pt")
    p.add_argument("--data-dir", type=str, required=True, help="folder written by generate_dataset.py")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--tolerance-nm", type=float, default=2.0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=str, default="pred_vs_true.png")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = FocusNet(in_channels=1)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    target = ckpt.get("target", "signed")
    ds = HAADFFolderDataset(args.data_dir, split=args.split, augment=False, target=target)
    print(ds.summary())
    if abs(ds.max_defocus_nm - ckpt["max_defocus_nm"]) > 1e-6:
        print(f"WARNING: dataset range {ds.max_defocus_nm} nm differs from the checkpoint's "
              f"{ckpt['max_defocus_nm']} nm")
    max_defocus_nm = ds.max_defocus_nm
    structures = ds.structures
    if target == "abs":
        xlabel, ylabel = "True |C10| (distance from mid-sample, nm)", "Predicted distance (nm)"
    else:
        xlabel, ylabel = "True C10 (nm)", "Predicted C10 (nm)"

    preds, trues = [], []
    with torch.no_grad():
        for imgs, targets in DataLoader(ds, batch_size=args.batch_size, shuffle=False):
            preds.append(model(imgs.to(device)).cpu().numpy().flatten())
            trues.append(targets.numpy().flatten())
    preds = np.concatenate(preds) * max_defocus_nm
    trues = np.concatenate(trues) * max_defocus_nm
    if target == "abs":
        preds = np.clip(preds, 0, None)          # a distance cannot be negative

    err = np.abs(preds - trues)
    mae, rmse = err.mean(), np.sqrt(np.mean((preds - trues) ** 2))
    # best constant guess (computed on this set itself, which is generous to the baseline)
    baseline = np.abs(trues - (np.median(trues) if target == "abs" else 0.0)).mean()
    corr = np.corrcoef(preds, trues)[0, 1]
    within = 100 * np.mean(err <= args.tolerance_nm)
    print(f"\nMAE {mae:.2f} nm | RMSE {rmse:.2f} nm | corr {corr:.3f} | "
          f"{within:.0f}% within {args.tolerance_nm:g} nm")
    print(f"baseline (best constant guess): MAE {baseline:.2f} nm -> model is "
          f"{'BETTER' if mae < baseline else 'NOT better'} than guessing "
          f"({baseline / max(mae, 1e-9):.1f}x lower error)")

    print(f"\n{'structure':10s} {'images':>7s} {'MAE nm':>8s} {'baseline':>9s}")
    for name in np.unique(structures):
        m = structures == name
        ref = np.median(trues[m]) if target == "abs" else 0.0
        print(f"{name:10s} {m.sum():7d} {err[m].mean():8.2f} {np.abs(trues[m] - ref).mean():9.2f}")

    lim = max_defocus_nm * 1.1
    lo = 0 if target == "abs" else -lim
    plt.figure(figsize=(5.5, 5.5))
    for name in np.unique(structures):
        m = structures == name
        plt.scatter(trues[m], preds[m], s=8, alpha=0.6, label=name)
    plt.plot([lo, lim], [lo, lim], "k--", linewidth=1, label="y = x (perfect)")
    if target == "signed":
        plt.plot([-lim, lim], [lim, -lim], "r:", linewidth=1, label="y = -x (sign flip)")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"{args.split}: MAE {mae:.2f} nm (baseline {baseline:.2f}), corr {corr:.2f}",
              fontsize=9)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(args.out, dpi=130)
    print(f"\nsaved plot to {args.out}")


if __name__ == "__main__":
    main()
