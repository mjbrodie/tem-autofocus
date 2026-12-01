"""
predict.py

Use a trained model on a NEW image: it prints the estimated distance (nm) from the
reference focus (C10 = 0, the middle of the sample), patch by patch, with a summary.

    python predict.py --checkpoint focusnet.pt --data-dir data/srtio3_test --input myimage.nhdf
    python predict.py --checkpoint focusnet.pt --data-dir data/srtio3_test --input stack.nhdf --frames 0:300:30
    python predict.py --checkpoint focusnet.pt --pixel-size-ang 0.3125 --input image.npy

Accepted inputs: Nion Swift .nhdf (2D image or sequence; the pixel size is read from the
file), .npy (2D or stack), or .npz with an "images" array. For .npy/.npz give
--pixel-size-ang unless --data-dir is given (then the training pixel size is assumed).

WHAT THE NUMBER MEANS
---------------------
The model was trained to output |C10|, the UNSIGNED distance from the reference focus, in nm.
  * It does NOT say which side of focus you are on (over or under). A single HAADF image
    cannot tell you that. Take a second image at a known lens change to get the direction.
  * It is |C10| as defined in the simulations: the distance from the reference focus (the
    middle of the sample), not a reading you can compare directly with the lens value on the instrument.
  * It is only trustworthy for images that look like the training data: same kind of
    specimen, same pixel size, similar noise, within the trained range (see the warnings).

The image is cut into patches of the training size, each patch is normalised the same way
as in training (zero mean, unit standard deviation), and the model predicts each patch.
Patches that DISAGREE are a warning sign. Patches that agree do NOT prove the answer is
right: a model shown a specimen it has never seen can be consistently wrong.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import ndimage

from model import FocusNet


def load_input(path: Path, pixel_size_ang: float | None):
    """Returns array (H,W) or (N,H,W), and pixel size in Angstrom (or None if unknown)."""
    if path.suffix == ".nhdf":
        with h5py.File(path, "r") as f:
            ds = f["data/0"]
            props = json.loads(ds.attrs["properties"])
            data = ds[()]
        cals = props.get("dimensional_calibrations", [])
        scales = [c["scale"] for c in cals[-2:] if c.get("units") == "nm"]
        file_px = float(np.mean(scales)) * 10.0 if len(scales) == 2 else None   # nm -> Angstrom
        return data.astype(np.float32), pixel_size_ang or file_px
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32), pixel_size_ang
    if path.suffix == ".npz":
        with np.load(path) as z:
            return z["images"].astype(np.float32), pixel_size_ang
    raise ValueError(f"unsupported input type '{path.suffix}' (use .nhdf, .npy or .npz)")


def patches_of(img: np.ndarray, size: int, stride: int):
    h, w = img.shape
    return [img[i:i + size, j:j + size]
            for i in range(0, h - size + 1, stride) for j in range(0, w - size + 1, stride)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="focusnet.pt")
    p.add_argument("--input", required=True)
    p.add_argument("--data-dir", default=None, help="training folder: supplies the training pixel size")
    p.add_argument("--pixel-size-ang", type=float, default=None, help="pixel size of --input, Angstrom")
    p.add_argument("--train-pixel-size-ang", type=float, default=None,
                   help="pixel size the model was trained at (default: from --data-dir, else 0.3125)")
    p.add_argument("--frames", default="0:1", help="for stacks: start:stop:step (default: first frame only)")
    p.add_argument("--stride", type=int, default=None, help="patch spacing in pixels (default: no overlap)")
    p.add_argument("--csv", default=None, help="optional: write every patch prediction to this CSV")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    size, R, target = int(ckpt["image_size"]), float(ckpt["max_defocus_nm"]), ckpt.get("target", "signed")
    model = FocusNet(in_channels=1)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    if target != "abs":
        print("NOTE: this checkpoint predicts a SIGNED offset, which a single HAADF image can't determine; "
              "treat the output with great caution.")

    train_px = args.train_pixel_size_ang
    if train_px is None:
        train_px = (json.loads((Path(args.data_dir) / "manifest.json").read_text())["settings"]["pixel_size_ang"]
                    if args.data_dir else 0.3125)

    data, px = load_input(Path(args.input), args.pixel_size_ang)
    if data.ndim == 2:
        data = data[None]
    if data.ndim != 3:
        raise ValueError(f"expected a 2D image or a stack, got shape {data.shape}")
    a, b, *c = [int(x) if x else None for x in (args.frames.split(":") + ["", ""])[:3]]
    frame_ids = list(range(data.shape[0]))[slice(a, b, c[0] if c else None)]
    stride = args.stride or size

    print(f"input {args.input}: {data.shape[0]} frame(s) of {data.shape[1]}x{data.shape[2]} px; "
          f"model: {size}x{size} px patches, trained at {train_px:g} A/px, range 0..{R:g} nm")
    if px is None:
        print("WARNING: pixel size unknown; assuming it matches the training data. Give --pixel-size-ang.")
        px = train_px
    zoom = px / train_px
    if abs(zoom - 1) > 0.02:
        print(f"WARNING: pixel size {px:.4f} A differs from training {train_px:g} A; resampling by x{zoom:.3f}. "
              "Resampled noise is not like real detector noise, so treat results as rough.")

    rows, per_frame = [], []
    with torch.no_grad():
        for fi in frame_ids:
            img = data[fi]
            if abs(zoom - 1) > 0.02:
                img = ndimage.zoom(img, zoom, order=1)
            ps = patches_of(img, size, stride)
            if not ps:
                raise ValueError(f"image {img.shape} is smaller than one {size}x{size} patch")
            x = np.stack(ps)
            x = (x - x.mean(axis=(1, 2), keepdims=True)) / (x.std(axis=(1, 2), keepdims=True) + 1e-6)
            pred = model(torch.from_numpy(x).unsqueeze(1)).squeeze(1).numpy() * R
            if target == "abs":
                pred = np.clip(pred, 0, None)
            per_frame.append((fi, len(ps), float(np.median(pred)), float(pred.mean()), float(pred.std()),
                              float(pred.min()), float(pred.max())))
            rows += [(fi, k, float(v)) for k, v in enumerate(pred)]

    print(f"\n{'frame':>6s} {'patches':>8s} {'median nm':>10s} {'mean nm':>8s} {'std nm':>7s} {'min':>6s} {'max':>6s}")
    for r in per_frame:
        print(f"{r[0]:6d} {r[1]:8d} {r[2]:10.2f} {r[3]:8.2f} {r[4]:7.2f} {r[5]:6.2f} {r[6]:6.2f}")

    if len(per_frame) == 1:
        _, n, med, _, std, _, _ = per_frame[0]
        print(f"\nEstimated |C10| (distance from the reference focus): {med:.1f} nm (unsigned; spread across {n} patches: std {std:.1f} nm)")
        if med > 0.85 * R:
            print(f"WARNING: near the top of the trained range ({R:g} nm); the true distance may be larger.")
        if n > 1 and std > max(2.0, 0.4 * med):
            print("WARNING: patches disagree strongly; the image may differ from the training data "
                  "(different specimen, noise or pixel size), or the field of view is not uniform.")
    else:
        print("\nMultiple frames: read the per-frame values above (no single summary is meaningful when "
              "the frames are at different focus settings).")
        if any(r[2] > 0.85 * R for r in per_frame):
            print(f"WARNING: some frames are near the top of the trained range ({R:g} nm).")
    if args.csv:
        Path(args.csv).write_text("frame,patch,predicted_distance_nm\n" + "\n".join(f"{a},{b},{v:.3f}" for a, b, v in rows))
        print(f"saved per-patch predictions to {args.csv}")


if __name__ == "__main__":
    main()
