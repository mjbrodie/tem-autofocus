"""
train.py

Train FocusNet to predict defocus from a single image, and report the mean absolute
error (MAE) on a validation set in physical units (nm).

Trains on the abTEM images made by generate_dataset.py:

    python train.py --data-dir data/haadf_v1 --epochs 30 --device cuda

It trains on the "train" split and checks progress on the "val" split. Image size and
defocus range come from the dataset's manifest.

Run on CPU by default; pass --device cuda if a GPU is available.
The "baseline" printed at the start is the error of the best constant guess (always
the same answer): the model has learned something only if val_MAE gets well below it.
--target abs (default) predicts |C10|, the DISTANCE from C10 = 0 (the middle of the sample);
--target signed predicts C10 with its sign, i.e. which side too, which a single HAADF image cannot do (see haadf_dataset.py).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from haadf_dataset import HAADFFolderDataset
from model import FocusNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True, help="folder written by generate_dataset.py")
    p.add_argument("--no-augment", action="store_true", help="disable flips/90-degree rotations")
    p.add_argument("--target", choices=["abs", "signed"], default="abs",
                   help="abs = |C10|, distance from the middle of the sample (learnable from one image); "
                        "signed = which side too (needs more than one image; see README)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--checkpoint", type=str, default="focusnet.pt")
    return p.parse_args()


def make_loaders(args):
    """Returns train_loader, val_loader, max_defocus_nm, baseline_mae_nm."""
    train_ds = HAADFFolderDataset(args.data_dir, "train", augment=not args.no_augment, target=args.target)
    val_ds = HAADFFolderDataset(args.data_dir, "val", target=args.target)
    print(train_ds.summary())
    print(val_ds.summary())
    args.image_size = train_ds.image_size
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=len(train_ds) > args.batch_size)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    # best constant guess: 0 for a signed target, the training median for distance
    guess = 0.0 if args.target == "signed" else float(np.median(train_ds.targets_nm))
    baseline = float(np.abs(val_ds.targets_nm - guess).mean())
    return train_loader, val_loader, train_ds.max_defocus_nm, baseline


@torch.no_grad()
def evaluate(model, loader, device, max_defocus_nm):
    model.eval()
    abs_errs = []
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        preds = model(imgs)
        err_nm = (preds - targets).abs() * max_defocus_nm
        abs_errs.append(err_nm.cpu().numpy())
    return float(np.concatenate(abs_errs).mean())


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    train_loader, val_loader, max_defocus_nm, baseline_mae = make_loaders(args)
    print(f"device: {device} | target: {args.target} | "
          f"baseline (best constant guess): val MAE would be {baseline_mae:.2f} nm")

    model = FocusNet(in_channels=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = torch.nn.SmoothL1Loss()  # Huber loss: robust to occasional bad simulated samples

    best_mae = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        n_batches = 0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            opt.zero_grad()
            preds = model(imgs)
            loss = loss_fn(preds, targets)
            loss.backward()
            opt.step()
            running_loss += loss.item()
            n_batches += 1
        sched.step()

        val_mae_nm = evaluate(model, val_loader, device, max_defocus_nm)
        dt = time.time() - t0
        print(f"epoch {epoch:3d}/{args.epochs} | train_loss {running_loss / max(n_batches,1):.4f} "
              f"| val_MAE {val_mae_nm:8.2f} nm | {dt:.1f}s")

        if val_mae_nm < best_mae:
            best_mae = val_mae_nm
            torch.save({"model_state": model.state_dict(),
                        "max_defocus_nm": max_defocus_nm,
                        "image_size": args.image_size,
                        "target": args.target}, args.checkpoint)

    print(f"Best val MAE: {best_mae:.2f} nm. Checkpoint saved to {args.checkpoint}")


if __name__ == "__main__":
    train(parse_args())
