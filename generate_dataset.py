"""
generate_dataset.py

Generate a training set of simulated HAADF STEM images with abTEM.

WHAT IT DOES
------------
Each "sample" is one randomly chosen specimen: a crystal structure, a thickness,
an in-plane orientation, a random pattern and amplitude of atomic vibrations, and an electron dose.
For every sample we simulate a through-focus series and save it to its own file
(sample_000123.npz). Variety is what lets the network work on specimens it has
never seen, so *more different samples* beats *more images of the same sample*.

LABELS
------
The sample is stationary and the focus reference is fixed by definition: C10 = 0 is the
MIDDLE of the sample (positive = focus above it, negative = deeper). Every image is
labelled with its own C10 in nm, exactly as simulated. There is no best-focus label:
nothing is estimated from the images, and the label for an image is the same number
that was given to abTEM. (abTEM measures C10 from the entrance surface, so the code
shifts by thickness/2 before calling it.)

Images with |C10| <= --max-defocus-nm are kept, so labels lie in [-R, +R] for every
sample, whatever its thickness. The image contrast curve (std/mean) is still computed
and saved (grid_contrast) so you can see where the sharpest image really is, but it is
only a diagnostic: it never changes a label or removes an image.

FIELD OF VIEW
-------------
Every image is --image-size pixels square. By default every sample has the same pixel size, so the
same field of view (about 10 SrTiO3 unit cells). With --fov-cells MIN MAX each sample draws its own
field of view and the pixel size follows from it, so the model sees different magnifications.
The dose is per unit area (e-/A^2), so a larger pixel collects more electrons: low-magnification
images are less noisy per pixel than high-magnification ones.

SPLITS
------
Whole samples go to train / val / test (about 80/10/10), never individual images, so
the model can't pass the test by memorising a crystal. Use --holdout CeO2 (for
example) to keep an entire structure type out of training as "test_unseen", the
honest test of generalisation. Splits are decided when manifest.json is written, so
you can change them later without re-simulating:
    python generate_dataset.py --out data/haadf_v1 --manifest-only --holdout CeO2
(keep the same --seed; it is part of how samples are assigned to splits).

RESUMABLE
---------
Existing sample files are skipped, every sample's randomness comes from
(--seed, sample index), and a failed sample is logged rather than stopping the run.
You can stop and restart, or run several processes on different --start ranges.

SPEED
-----
Multislice is slow on CPU: use --quick to test, and --device gpu for real runs.
The script prints seconds per sample, so time a few before launching thousands.

EXAMPLES
--------
    python generate_dataset.py --out data/haadf_test --n-samples 6 --quick --image-size 64
    python generate_dataset.py --out data/haadf_v1 --n-samples 300 --device gpu --holdout CeO2
"""

from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from dataclasses import replace
from pathlib import Path

import ase.build
import ase.io
import numpy as np
from ase.spacegroup import crystal

import abtem
from abtem_haadf_save import (SimConfig, build_structure, make_potential,
                              postprocess, simulate_haadf_series)


# ----------------------------------------------------------------------
# Structure library (built with ASE, no files needed)
# ----------------------------------------------------------------------
# Each entry: (builder, thickness range in nm). Thickness None = a single 2D layer.

def _srtio3():
    a = 3.905
    return crystal(["Sr", "Ti", "O"], basis=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0)],
                   spacegroup=221, cellpar=[a, a, a, 90, 90, 90])

def _ceo2():
    a = 5.411
    return crystal(["Ce", "O"], basis=[(0, 0, 0), (.25, .25, .25)],
                   spacegroup=225, cellpar=[a, a, a, 90, 90, 90])

def _si():
    return ase.build.bulk("Si", "diamond", a=5.431, cubic=True)

def _au():
    return ase.build.bulk("Au", "fcc", a=4.078, cubic=True)

def _mos2():
    return ase.build.mx2("MoS2", "2H", a=3.16, thickness=3.19, vacuum=4)

def _wse2():
    return ase.build.mx2("WSe2", "2H", a=3.28, thickness=3.34, vacuum=4)

def _graphene():
    return ase.build.graphene(formula="C2", a=2.46, thickness=0.0, vacuum=4)

def _hbn():
    return ase.build.graphene(formula="BN", a=2.50, thickness=0.0, vacuum=4)

STRUCTURES = {
    "SrTiO3":   (_srtio3, (2.0, 12.0)),
    "CeO2":     (_ceo2, (2.0, 10.0)),
    "Si_001":   (_si, (2.0, 12.0)),
    "Au_001":   (_au, (2.0, 8.0)),
    "MoS2":     (_mos2, None),
    "WSe2":     (_wse2, None),
    "graphene": (_graphene, None),
    "hBN":      (_hbn, None),
}


def _orthogonal_unit_cell(atoms):
    """abTEM's scan/tiling logic needs a rectangular cell."""
    if not np.allclose(atoms.cell.angles(), 90.0, atol=1e-3):
        atoms = abtem.orthogonalize_cell(atoms)
    return atoms


def register_cif(path: str, thickness_nm=(2.0, 12.0)):
    """
    Add your own structure file (e.g. your SrTiO3 CIF) to the library.

    The file is read ONCE here (each sample then gets a copy), so any reader warning, such as
    ASE's note about the CIF's "crystal system" tag, appears once instead of once per sample.
    A one-line summary is printed so you can check the structure at a glance.
    """
    name = Path(path).stem
    atoms = ase.io.read(path)
    a, b, c = atoms.cell.lengths()
    print(f"loaded {path} as '{name}': {atoms.get_chemical_formula()}, {len(atoms)} atoms, "
          f"cell {a:.3f} x {b:.3f} x {c:.3f} A, angles {np.round(atoms.cell.angles(), 1).tolist()}")
    STRUCTURES[name] = (lambda a=atoms: a.copy(), thickness_nm)
    return name


# ----------------------------------------------------------------------
# Best-focus estimation
# ----------------------------------------------------------------------

def estimate_best_focus(c10_nm, contrast):
    """
    Defocus of maximum contrast: grid argmax refined by a parabola through the
    peak and its neighbours. Returns None if the peak sits at the edge of the
    simulated window (the true peak may lie outside it, so we can't trust it).
    """
    order = np.argsort(c10_nm)
    x, y = np.asarray(c10_nm, float)[order], np.asarray(contrast, float)[order]
    i0 = int(np.argmax(y))
    if i0 == 0 or i0 == len(x) - 1:
        return None
    lo, hi = max(0, i0 - 2), min(len(x), i0 + 3)
    a, b, _ = np.polyfit(x[lo:hi], y[lo:hi], 2)
    if a >= 0:
        return float(x[i0])
    return float(np.clip(-b / (2 * a), x[lo], x[hi - 1]))


# ----------------------------------------------------------------------
# One sample
# ----------------------------------------------------------------------

def assign_split(idx: int, structure: str, seed: int, holdout) -> str:
    if structure in holdout:
        return "test_unseen"
    r = np.random.default_rng([seed, idx, 7]).random()
    return "test" if r < 0.10 else "val" if r < 0.20 else "train"


def generate_sample(idx: int, args, base_cfg: SimConfig):
    """Simulate one specimen. Returns (meta dict, arrays dict) or (reason string, None)."""
    rng = np.random.default_rng([args.seed, idx])

    # ---- random specimen ----
    name = str(rng.choice(args.structure_names))
    builder, t_range = STRUCTURES[name]
    unit = _orthogonal_unit_cell(builder())
    ax, ay, c = unit.cell.lengths()
    if t_range is None:                                   # 2D layer
        nz, thickness_nm = 1, float(np.ptp(unit.positions[:, 2])) / 10
    else:
        t_lo, t_hi = args.thickness_nm or t_range         # --thickness-nm overrides the library default
        if args.quick and not args.thickness_nm:
            t_hi = min(t_hi, 3.0)
        target = rng.uniform(t_lo, max(t_lo, t_hi))
        nz = max(1, round(target * 10 / c))
        thickness_nm = nz * c / 10
    nx, ny = math.ceil(args.min_lateral / ax), math.ceil(args.min_lateral / ay)
    rotation = float(rng.uniform(0, 360))
    sigma = float(rng.uniform(0.04, 0.12))                # Angstrom, thermal vibrations
    dose = float(args.dose * np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    noise_seed = int(rng.integers(0, 2**31 - 1))
    # Each sample gets its own random pattern of atomic vibrations. This comes from a SEPARATE
    # random stream so adding it did not change any of the other per-sample choices.
    phonon_seed = int(np.random.default_rng([args.seed, idx, 11]).integers(0, 2**31 - 1))

    # Field of view. The image is always --image-size pixels, so a wider field of view means a larger
    # pixel size (lower magnification). Without --fov-cells every sample uses the default pixel size.
    # This draw comes from its OWN random stream, so it changes none of the other per-sample choices.
    if args.fov_cells:
        fov_cells = float(np.random.default_rng([args.seed, idx, 13]).uniform(*args.fov_cells))
        pixel_size = fov_cells * ax / args.image_size          # Angstrom per pixel
    else:
        pixel_size = base_cfg.final_sampling
        fov_cells = args.image_size * pixel_size / ax

    # tile the one scanned cell enough to survive rotation + crop (needs ~1.5x the image)
    need_px = math.ceil(1.5 * args.image_size)
    tiles = (math.ceil(need_px * pixel_size / ax),
             math.ceil(need_px * pixel_size / ay))
    cfg = replace(base_cfg, repetitions=(nx, ny, nz), sigma=sigma, dose_per_area=dose,
                  tiles=tiles, use_frozen_phonons=True, seed=phonon_seed, final_sampling=pixel_size)

    # ---- through-focus window (C10 in nm; 0 = MIDDLE of the sample, + above, - below) ----
    # The sample is stationary and C10 = 0 is the reference, so the window does not depend on the
    # thickness: it only has to cover +/-R. abTEM measures C10 from the entrance surface, so we
    # shift by half the thickness before simulating.
    R = args.max_defocus_nm
    half_t = thickness_nm / 2
    pad = 0.5 * args.defocus_step                    # so jittered points still reach +/-R
    grid = np.arange(-(R + pad), R + pad + 1e-9, args.defocus_step)
    grid = np.sort(grid + rng.uniform(-0.25, 0.25, grid.size) * args.defocus_step)
    sim_c10 = grid - half_t            # the same focus values in abTEM's entrance-surface frame

    # ---- simulate ----
    potential = make_potential(build_structure(cfg, unit_cell=unit), cfg)
    raw = simulate_haadf_series(potential, sim_c10, cfg, max_batch=args.max_batch)   # noise-free, one unit cell
    arr = np.asarray(raw.array)
    contrast = arr.std(axis=(1, 2)) / arr.mean(axis=(1, 2))
    peak = estimate_best_focus(grid, contrast)       # DIAGNOSTIC ONLY (None if not bracketed); never used for labels
    labels = grid.copy()                             # the label is the C10 that was simulated
    keep = np.abs(grid) <= R
    if keep.sum() < args.min_images:
        return f"only {int(keep.sum())} images within +/-{R:g} nm", None

    final = postprocess(raw, cfg, noise_seed=noise_seed, rotate_deg=rotation, crop_px=args.image_size)
    images = np.asarray(final.array, dtype=np.float32)[keep]

    meta = dict(
        idx=idx, structure=name, seed=args.seed, phonon_seed=phonon_seed,
        thickness_nm=round(thickness_nm, 3), rotation_deg=round(rotation, 2),
        sigma_ang=round(sigma, 4), dose_e_per_ang2=round(dose, 1), num_configs=cfg.num_configs,
        repetitions=[nx, ny, nz], n_images=int(keep.sum()),
        pixel_size_ang=round(pixel_size, 4), fov_cells=round(fov_cells, 2),
        contrast_peak_c10_nm=None if peak is None else round(peak, 3),
        label="c10_mid_sample", c10_origin="mid_sample",
    )
    kept_c10 = grid[keep]
    image_names = np.array([f"{name}_Sample {idx}_C10={c:+.2f}" for c in kept_c10])
    arrays = dict(images=images, labels_nm=labels[keep].astype(np.float32),
                  c10_nm=kept_c10.astype(np.float32), image_names=image_names,
                  grid_c10_nm=grid.astype(np.float32), grid_contrast=contrast.astype(np.float32))
    return meta, arrays


# ----------------------------------------------------------------------
# Manifest + driver
# ----------------------------------------------------------------------

def write_manifest(out_dir: Path, args, base_cfg: SimConfig):
    samples = []
    for f in sorted(out_dir.glob("sample_*.npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta_json"]))
        meta["file"] = f.name
        meta["split"] = assign_split(meta["idx"], meta["structure"], meta.get("seed", args.seed), args.holdout)
        samples.append(meta)
    fovs = [s["fov_cells"] for s in samples if "fov_cells" in s]
    pxs = [s["pixel_size_ang"] for s in samples if "pixel_size_ang" in s]
    manifest = dict(
        settings=dict(image_size=args.image_size, max_defocus_nm=args.max_defocus_nm,
                      label="c10_mid_sample", pixel_size_ang=base_cfg.final_sampling,   # nominal; each sample's own is in its meta
                      pixel_size_range_ang=[min(pxs), max(pxs)] if pxs else None,
                      fov_cells_range=[min(fovs), max(fovs)] if fovs else None,
                      energy_ev=base_cfg.energy_ev, semiangle_cutoff_mrad=base_cfg.semiangle_cutoff,
                      haadf_mrad=[base_cfg.haadf_inner, base_cfg.haadf_outer],
                      c12_nm=base_cfg.c12_nm, phi12_deg=base_cfg.phi12_deg,
                      background_noise_std=base_cfg.background_noise_std,
                      holdout=list(args.holdout), seed=args.seed),
        samples=samples,
    )
    tmp = out_dir / "manifest.json.tmp"          # write to a temp file first, then swap it in,
    tmp.write_text(json.dumps(manifest, indent=1))  # so an interrupt can never leave a half-written manifest
    tmp.replace(out_dir / "manifest.json")
    counts = {}
    for s in samples:
        counts[s["split"]] = counts.get(s["split"], 0) + 1
    print(f"manifest: {len(samples)} samples, split counts {counts}, "
          f"{sum(s['n_images'] for s in samples)} images")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--n-samples", type=int, default=50)
    p.add_argument("--start", type=int, default=0, help="first sample index (for parallel runs)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--image-size", type=int, default=128, help="output image size, pixels")
    p.add_argument("--max-defocus-nm", type=float, default=15.0,
                   help="keep images with |C10| <= this, nm (the model's working range around mid-sample)")
    p.add_argument("--sampling", type=float, default=0.06, help="potential sampling, Angstrom")
    p.add_argument("--num-configs", type=int, default=3, help="frozen-phonon configurations")
    p.add_argument("--defocus-step", type=float, default=2.0, help="through-focus spacing, nm")
    p.add_argument("--dose", type=float, default=1e5, help="base dose e-/A^2 (varied 0.5x-2x per sample)")
    p.add_argument("--thickness-nm", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                   help="sample thickness range in nm for every 3D structure (e.g. --thickness-nm 70 80). "
                        "Default: each structure's own range from the library (2-12 nm). "
                        "Overrides the 3 nm cap that --quick applies.")
    p.add_argument("--fov-cells", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                   help="field of view in unit cells across the image, drawn uniformly per sample "
                        "(e.g. --fov-cells 7 15). The image stays --image-size pixels, so the pixel size "
                        "changes: fov = pixel size x image size / cell edge. Default: every sample uses "
                        "the default pixel size (0.3125 A, about 10 cells of SrTiO3).")
    p.add_argument("--min-lateral", type=float, default=12.0,
                   help="min simulation cell width, Angstrom (use ~30-40 for thick samples)")
    p.add_argument("--min-images", type=int, default=6)
    p.add_argument("--structures", nargs="+", default=None, help="subset of the library to use")
    p.add_argument("--cif", nargs="+", default=[], help="extra structure files to add to the library")
    p.add_argument("--holdout", nargs="+", default=[], help="structure names kept out of training")
    p.add_argument("--manifest-only", action="store_true",
                   help="don't simulate; just rebuild manifest.json (e.g. after changing --holdout)")
    p.add_argument("--save-images", action="store_true",
                   help="also write one PNG per image into OUT/images/, named like 'SrTiO3_Sample 0_C10=-2.23.png'")
    p.add_argument("--progress", action="store_true",
                   help="show a live progress bar inside each sample (useful for long, thick-sample runs)")
    p.add_argument("--max-batch", default="auto",
                   help="probe positions propagated at once: 'auto' (default) or an integer such as 8. "
                        "Smaller values use less GPU memory; try 8 if a small GPU warns about cuFFT plans.")
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--quick", action="store_true", help="tiny/fast settings for testing the plumbing")
    args = p.parse_args()
    args.max_batch = int(args.max_batch) if str(args.max_batch).isdigit() else args.max_batch
    if args.quick:
        args.sampling, args.num_configs, args.defocus_step, args.min_lateral = 0.07, 1, 3.0, 10.0
    for path in args.cif:
        register_cif(path)
    args.structure_names = args.structures or list(STRUCTURES)
    unknown = [n for n in args.structure_names + args.holdout if n not in STRUCTURES]
    if unknown:
        p.error(f"unknown structure(s) {unknown}; available: {list(STRUCTURES)}")
    return args


def save_png_images(out_dir: Path, arrays: dict):
    """Write one PNG per kept image, named like 'SrTiO3_Sample 0_C10=-2.23.png'.
    All images of a sample share one grey scale, so defocus blur is visible between them."""
    import matplotlib.image as mpimg
    folder = out_dir / "images"
    folder.mkdir(exist_ok=True)
    imgs = arrays["images"]
    lo, hi = float(imgs.min()), float(np.percentile(imgs, 99.8))
    for img, nm in zip(imgs, arrays["image_names"]):
        mpimg.imsave(folder / f"{nm}.png", img, cmap="gray", vmin=lo, vmax=hi)


def main():
    args = parse_args()
    if args.device == "gpu":
        abtem.config.set({"device": "gpu"})
    if args.progress:
        abtem.config.set({"diagnostics.progress_bar": True})
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = SimConfig(sampling=args.sampling, num_configs=args.num_configs)
    if args.manifest_only:
        write_manifest(out_dir, args, base_cfg)
        return

    done = failed = skipped = 0
    t_start = time.time()
    for k, idx in enumerate(range(args.start, args.start + args.n_samples)):
        path = out_dir / f"sample_{idx:06d}.npz"
        if path.exists():
            skipped += 1
            continue
        t0 = time.time()
        try:
            meta, arrays = generate_sample(idx, args, base_cfg)
        except Exception:
            failed += 1
            (out_dir / "errors.log").open("a").write(f"--- sample {idx}\n{traceback.format_exc()}\n")
            print(f"[{k + 1}/{args.n_samples}] sample {idx}: FAILED (see errors.log)")
            continue
        if arrays is None:
            failed += 1
            (out_dir / "errors.log").open("a").write(f"--- sample {idx}: skipped, {meta}\n")
            print(f"[{k + 1}/{args.n_samples}] sample {idx}: skipped ({meta})")
            continue
        np.savez_compressed(path, meta_json=json.dumps(meta), **arrays)
        if args.save_images:
            save_png_images(out_dir, arrays)
        done += 1
        print(f"[{k + 1}/{args.n_samples}] sample {idx}: {meta['structure']:9s} "
              f"{meta['thickness_nm']:5.1f} nm, FOV {meta['fov_cells']:4.1f} cells, {meta['n_images']:2d} images, "
              f"contrast peak {meta['contrast_peak_c10_nm'] if meta['contrast_peak_c10_nm'] is not None else float('nan'):+6.1f} nm, {assign_split(idx, meta['structure'], args.seed, args.holdout):11s}"
              f" ({time.time() - t0:.0f} s)")

    print(f"done: {done} new, {skipped} already existed, {failed} failed/skipped "
          f"in {(time.time() - t_start) / 60:.1f} min")
    write_manifest(out_dir, args, base_cfg)


if __name__ == "__main__":
    main()
