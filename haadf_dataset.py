"""
haadf_dataset.py

Loads the folder written by generate_dataset.py and serves (image, label) pairs
to PyTorch.

    train_ds = HAADFFolderDataset("data/haadf_v1", split="train", augment=True)
    val_ds   = HAADFFolderDataset("data/haadf_v1", split="val")

Splits are made per SAMPLE by the generator (train / val / test, plus
"test_unseen" if you used --holdout), so this class just selects the samples
whose recorded split matches.

What each item looks like
-------------------------
image : (1, H, W) float32, normalised to zero mean / unit std per image. Detectors
        and acquisition software scale intensity differently, so the network
        should not depend on absolute brightness.
label : (1,) float32, divided by max_defocus_nm. Multiply a prediction by
        `dataset.max_defocus_nm` to get nm back. What the label means depends on `target`:

  target="abs"    (default) |C10|: UNSIGNED distance from the reference (the middle of the sample), in [0, 1].
  target="signed" C10 itself, with its sign, in [-1, 1].

Why "abs" is the default: a HAADF image at +8 nm from focus looks almost exactly like
one at -8 nm, so a single image cannot tell you which side of focus you are on, and a
network asked for the signed value is expected to struggle (this was seen on an earlier
simulator and has not been re-checked on the abTEM data). The unsigned distance is
learnable from one image. To get the sign, combine predictions from two images taken at
known lens offsets (see README).

Augmentation (train only)
-------------------------
Random flips and 90-degree rotations. These are exact (no interpolation, so the
detector noise stays pixel-independent) and do not change defocus. CAUTION: once you
simulate astigmatism, rotating or flipping an image also changes where the
astigmatism points, so turn augmentation off or adjust the astigmatism labels then.

Memory
------
Everything for the chosen split is loaded into RAM up front (simple and fast).
128x128 float32 images are 64 kB each, so 100,000 images is about 6.5 GB. For
larger sets, store/load float16 or switch to lazy per-file loading.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_manifest(root):
    """Read <root>/manifest.json, with a clear message if it is missing or damaged."""
    path = Path(root) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. It is written when generate_dataset.py finishes; "
                                f"if the run was interrupted, rebuild it from the samples on disk with:\n"
                                f"  python generate_dataset.py --out {root} --manifest-only --image-size <N>")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is damaged or incomplete ({e}). Rebuild it without re-simulating:\n"
                         f"  python generate_dataset.py --out {root} --manifest-only --image-size <N>") from None


class HAADFFolderDataset(Dataset):
    def __init__(self, root, split: str = "train", augment: bool = False, target: str = "abs"):
        assert target in ("abs", "signed"), "target must be 'abs' or 'signed'"
        self.target = target
        self.root = Path(root)
        manifest = load_manifest(self.root)
        self.settings = manifest["settings"]
        self.max_defocus_nm = float(self.settings["max_defocus_nm"])
        self.image_size = int(self.settings["image_size"])
        self.augment = augment

        chosen = [s for s in manifest["samples"] if s["split"] == split]
        if not chosen:
            counts = {}
            for s in manifest["samples"]:
                counts[s["split"]] = counts.get(s["split"], 0) + 1
            raise ValueError(f"No samples in split '{split}'. Available splits: {counts}. "
                             "Generate more samples (about 10% each go to val and test).")

        images, labels, structures, thickness, sample_ids = [], [], [], [], []
        for s in chosen:
            with np.load(self.root / s["file"]) as z:
                images.append(z["images"])
                labels.append(z["labels_nm"])
            n = len(labels[-1])
            structures += [s["structure"]] * n
            thickness += [s["thickness_nm"]] * n
            sample_ids += [s["idx"]] * n

        x = np.concatenate(images).astype(np.float32)               # (N, H, W)
        mean = x.mean(axis=(1, 2), keepdims=True)
        std = x.std(axis=(1, 2), keepdims=True) + 1e-6
        x = (x - mean) / std
        self.images = torch.from_numpy(x).unsqueeze(1)               # (N, 1, H, W)
        y = np.concatenate(labels).astype(np.float32)
        self.labels_nm = y                                   # always the signed truth, in nm
        self.targets_nm = np.abs(y) if target == "abs" else y  # what the network is trained to predict
        self.labels = torch.from_numpy(self.targets_nm / self.max_defocus_nm).unsqueeze(1)
        self.structures = np.array(structures)
        self.thickness_nm = np.array(thickness, dtype=np.float32)
        self.sample_ids = np.array(sample_ids)
        self.split = split

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if self.augment:
            if torch.rand(()) < 0.5:
                img = torch.flip(img, dims=(-1,))
            img = torch.rot90(img, k=int(torch.randint(0, 4, ())), dims=(-2, -1))
        return img, self.labels[i]

    def summary(self) -> str:
        names, counts = np.unique(self.structures, return_counts=True)
        mem = self.images.numel() * 4 / 1e9
        return (f"split '{self.split}': {len(self)} images from {len(np.unique(self.sample_ids))} samples "
                f"({', '.join(f'{n}:{c}' for n, c in zip(names, counts))}); "
                f"{self.image_size}x{self.image_size} px, {mem:.2f} GB in RAM; "
                f"target '{self.target}' {self.targets_nm.min():+.1f}..{self.targets_nm.max():+.1f} nm")
