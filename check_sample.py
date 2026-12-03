"""Print a sample's contrast curve and its training labels side by side.

The label of each image is its C10 in nm (0 = middle of the sample). The contrast curve is
only a diagnostic: it shows where the sharpest image actually is, but it is not used for labels.

Usage:  python check_sample.py data/train1/sample_000000.npz
"""
import json
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "data/train1/sample_000000.npz"
d = np.load(path, allow_pickle=True)
meta = json.loads(str(d["meta_json"]))

grid_c10, grid_contrast = d["grid_c10_nm"], d["grid_contrast"]
c10, labels = d["c10_nm"], d["labels_nm"]


def is_kept(c):
    return bool(np.min(np.abs(c10 - c)) < 0.01)   # tolerance: arrays may differ in float precision


print(f"Scanned {len(grid_c10)} focus values, kept {len(c10)} images (|C10| <= R)\n")

print("1) Contrast curve (diagnostic only): every scanned C10")
print("   C10 (nm)   contrast   kept?")
top = int(np.argmax(grid_contrast))
for i, (c, k) in enumerate(zip(grid_c10, grid_contrast)):
    note = ("kept" if is_kept(c) else "dropped") + ("   <-- highest contrast" if i == top else "")
    print(f"  {c:8.2f}  {k:9.4f}   {note}")

print("\n2) Kept images: C10 and label (they are the same number)")
print("   C10 (nm)   label (nm)")
for c, l in zip(c10, labels):
    print(f"  {c:8.2f}  {l:10.2f}")

peak = meta.get("contrast_peak_c10_nm")
print(f"\nFitted contrast peak (diagnostic): {peak if peak is not None else 'not bracketed'} nm; "
      f"a peak far from 0 means the sharpest image is not at the middle of the sample")
print("Settings:", {k: meta[k] for k in meta if k in ("thickness_nm", "fov_cells", "pixel_size_ang", "sigma_ang", "dose_e_per_ang2", "num_configs")})
