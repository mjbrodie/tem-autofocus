"""
abtem_haadf_save.py  (v3: Nion/Krivanek conventions, nm units, background noise)

Simulates a labeled through-focus series of HAADF STEM images with abTEM and
saves it for ML training. The simulation settings from the notebook
(CIF + repetitions, FrozenPhonons, gpts/slice_thickness) live in SimConfig.

Typical use from a notebook:

    from abtem_haadf_save import SimConfig, run_through_focus
    cfg = SimConfig(quick_test=True)          # small/fast sanity run
    images, defoci_nm = run_through_focus(cfg, np.linspace(-15, 15, 7),   # defocus C10 in nm
                                       out_path="srtio3_haadf",
                                       formats=("npz", "nhdf"),
                                       nhdf_as_sequence=True)   # False = one .nhdf per image

Or from a terminal:  python abtem_haadf_save.py

CONVENTIONS (Nion / Krivanek notation)
--------------------------------------
* Aberrations use Krivanek's polar notation, which is also what abTEM implements:
    C10  = defocus.  NEGATIVE C10 = underfocus (focus deeper in the sample).   [nm]
    C12  = two-fold astigmatism magnitude, phi12 = its angle.          [nm, degrees]
  Defocus and astigmatism are given in NANOMETRES everywhere in this file's API
  (converted to abTEM's Angstrom/radians internally). Other lengths (sampling,
  blur, sigma, slice thickness) are still in Angstrom.
* NOTE: earlier versions of this script took abTEM's `defocus` (= -C10) in Angstrom,
  so a defocus of +x there is C10 = -x here. Same physics, flipped label.
* Background noise: `background_noise_std` is additive Gaussian detector/background
  noise in ELECTRONS PER PIXEL, added after Poisson shot noise. It is held fixed
  for now; it only applies when `dose_per_area` is set (units are electrons).
* Not verified here: the sign/direction of phi12 against your instrument's own
  readout. Nion often reports astigmatism as Cartesian components (C12.a, C12.b);
  abTEM's helper for that uses other sign conventions, so convert only after
  checking a known value on the microscope.

Tested against abTEM 1.0.11.
"""

from __future__ import annotations

import datetime
import json
import uuid
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np
import ase.io
import abtem
from scipy import ndimage

abtem.config.set({"diagnostics.progress_bar": False})


# ----------------------------------------------------------------------
# All simulation settings in one place (defaults = your notebook's values)
# ----------------------------------------------------------------------

@dataclass
class SimConfig:
    # --- structure (notebook cells 1-2) ---
    cif_path: str = "data/SrTiO3.cif"
    repetitions: tuple = (5, 5, 40)
    use_frozen_phonons: bool = True
    num_configs: int = 10
    sigma: float = 0.1            # Angstrom, thermal displacement
    seed: int = 100

    # --- potential (notebook cell 4) ---
    gpts: int = 432
    sampling: float | None = None  # Angstrom/pixel of the potential; if set, used INSTEAD of gpts
    slice_thickness: float = 2.0  # Angstrom

    # --- probe / detector ---
    # NOTE: notebook used 80 kV for the plane wave but 150 kV for the probe.
    # 80 kV matches your Nion data, so that's the default here.
    energy_ev: float = 80e3
    semiangle_cutoff: float = 35.0  # mrad probe semi-angle (your Nion file: condenser_setting 35mrad1i)
    haadf_inner: float = 90.0       # mrad
    haadf_outer: float = 200.0      # mrad
    c12_nm: float = 0.0             # two-fold astigmatism magnitude C12 (Krivanek), nm
    phi12_deg: float = 0.0          # two-fold astigmatism angle phi12 (Krivanek), degrees

    # --- post-processing (turns one scanned unit cell into a training image) ---
    tiles: tuple = (10, 10)         # repeat the scanned cell this many times
    final_sampling: float = 0.3125  # Angstrom/pixel (matches your Nion data: 0.03125 nm)
    blur_sigma: float = 0.5         # Angstrom, finite source size / vibrations
    dose_per_area: float | None = 1e5  # e-/Angstrom^2; None = noise-free
    # Additive Gaussian background/detector noise, electrons per pixel (std), applied
    # after Poisson noise. PLACEHOLDER value held fixed for now -- calibrate it from
    # a vacuum/dark region of real frames when you want to change it.
    background_noise_std: float = 1.0

    # --- shortcut for fast sanity checks ---
    quick_test: bool = False

    def __post_init__(self):
        if self.quick_test:
            self.repetitions = (2, 2, 6)
            self.num_configs = 3
            self.gpts = 160
            self.tiles = (6, 6)


# ----------------------------------------------------------------------
# Pipeline steps
# ----------------------------------------------------------------------

def build_structure(cfg: SimConfig, unit_cell=None):
    """Notebook cell 1: read the CIF (or use the given unit cell) and repeat it."""
    if unit_cell is None:
        unit_cell = ase.io.read(cfg.cif_path)
    return unit_cell * cfg.repetitions


def make_potential(atoms, cfg: SimConfig):
    """Notebook cells 2 + 4: optional frozen phonons, then the Potential."""
    if cfg.use_frozen_phonons:
        atoms = abtem.FrozenPhonons(
            atoms, num_configs=cfg.num_configs, sigmas=cfg.sigma, seed=cfg.seed
        )
    if cfg.sampling is not None:
        return abtem.Potential(atoms, sampling=cfg.sampling, slice_thickness=cfg.slice_thickness)
    return abtem.Potential(atoms, gpts=cfg.gpts, slice_thickness=cfg.slice_thickness)


def simulate_haadf_series(potential, defocus_values_nm, cfg: SimConfig, max_batch="auto"):
    """
    Scan ONE unit cell of the structure for every defocus value at once.

    - `defocus_values_nm` are Krivanek C10 values in nm (negative = underfocus).
      Passing an array makes abTEM treat C10 as an ensemble axis, so the result
      has shape (n_defocus, ny, nx), in the order given.
    - Astigmatism (cfg.c12_nm, cfg.phi12_deg) is the same for every image in the series.
    - Scanning through a FrozenPhonons potential averages the configurations
      automatically (no .mean(0) needed).
    - endpoint=False keeps the scan periodic so it can be tiled seamlessly.
    """
    probe = abtem.Probe(
        energy=cfg.energy_ev,
        semiangle_cutoff=cfg.semiangle_cutoff,
        C10=np.asarray(defocus_values_nm, dtype=float) * 10.0,   # nm -> Angstrom
        C12=cfg.c12_nm * 10.0,                                    # nm -> Angstrom
        phi12=np.deg2rad(cfg.phi12_deg),                          # degrees -> radians
    )
    probe.grid.match(potential)

    scan = abtem.GridScan(
        start=(0, 0),
        end=(1 / cfg.repetitions[0], 1 / cfg.repetitions[1]),
        sampling=probe.aperture.nyquist_sampling,
        fractional=True,
        potential=potential,
        endpoint=False,
    )
    haadf = abtem.AnnularDetector(inner=cfg.haadf_inner, outer=cfg.haadf_outer)
    # max_batch = how many probe positions are propagated at once. "auto" lets abTEM decide; a smaller
    # integer uses less (GPU) memory per step, which can matter on a small card.
    return probe.scan(potential, scan=scan, detectors=haadf, max_batch=max_batch).compute()


def _rotate_and_crop(images, rotate_deg: float, crop_px: int | None):
    """Rotate every image about its centre, then centre-crop to crop_px x crop_px."""
    arr = np.asarray(images.array)
    if rotate_deg:
        arr = ndimage.rotate(arr, rotate_deg, axes=(-2, -1), reshape=False, order=3, mode="reflect")
    if crop_px:
        h, w = arr.shape[-2:]
        assert h >= crop_px and w >= crop_px, f"image {h}x{w} smaller than crop {crop_px}"
        i0, j0 = (h - crop_px) // 2, (w - crop_px) // 2
        arr = arr[..., i0:i0 + crop_px, j0:j0 + crop_px]
    return images.__class__(np.ascontiguousarray(arr), sampling=images.sampling,
                            ensemble_axes_metadata=images.ensemble_axes_metadata,
                            metadata=images.metadata)


def postprocess(images, cfg: SimConfig, noise_seed: int | None = 0,
                rotate_deg: float = 0.0, crop_px: int | None = None):
    """
    Tile -> interpolate to the target pixel size -> blur -> (rotate + crop)
    -> shot noise -> background noise. Rotation happens BEFORE the noise so the
    noise stays independent from pixel to pixel, as in real detectors.
    """
    out = images.tile(cfg.tiles)
    out = out.interpolate(sampling=cfg.final_sampling)
    if cfg.blur_sigma:
        out = out.gaussian_filter(cfg.blur_sigma)
    if rotate_deg or crop_px:
        out = _rotate_and_crop(out, rotate_deg, crop_px)
    if cfg.dose_per_area is not None:
        out = out.poisson_noise(dose_per_area=cfg.dose_per_area, seed=noise_seed)
        if cfg.background_noise_std:
            out = out.copy()   # make sure we own the array before modifying it
            rng = np.random.default_rng(None if noise_seed is None else noise_seed + 1)
            noise = rng.normal(0.0, cfg.background_noise_std, out.array.shape)
            out.array[...] += noise.astype(out.array.dtype)   # independent for every image
    elif cfg.background_noise_std:
        warnings.warn("background_noise_std is in electrons/pixel and is only applied when "
                      "dose_per_area is set; the images are noise-free.")
    return out


# ----------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------

def save_zarr(images, path: str):
    """abTEM-native: keeps calibrations/axes. Reopen with abtem.from_zarr(path)."""
    images.to_zarr(path, overwrite=True)


def save_npz(images, defoci_nm, path: str, cfg: SimConfig | None = None):
    """
    Plain arrays for PyTorch: images (N,H,W) float32 + defoci_nm (N,) = Krivanek C10 in nm.
    (The key is `defoci_nm`, not the old `defoci`, so old Angstrom loaders fail loudly.)
    If cfg is given, the astigmatism and background-noise settings are saved too.
    """
    arr = np.asarray(images.array).astype(np.float32)
    extra = {}
    if cfg is not None:
        extra = dict(c12_nm=cfg.c12_nm, phi12_deg=cfg.phi12_deg,
                     background_noise_std=cfg.background_noise_std)
    np.savez_compressed(path, images=arr, defoci_nm=np.asarray(defoci_nm, dtype=np.float32), **extra)
    return arr



def _json_safe(obj):
    """Make the SimConfig / defocus values JSON-serializable."""
    return json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def save_nhdf(images, defoci_nm, path, cfg: SimConfig, title: str = "Simulated HAADF",
              as_sequence: bool = True):
    """
    Export simulated HAADF images as Nion Swift .nhdf file(s).

    Layout matches what Swift's own importer reads (HDF5Handler.py,
    'nhdf-io-handler'): an HDF5 group "data" containing dataset "0" whose
    "properties" attribute is the data item's JSON.

    as_sequence=True  -> ONE file, a 3D sequence (N, H, W), like your raw
                         'Sequence-HADF-55.nhdf'. Defocus values (C10, nm) are stored in
                         metadata["simulation"]["defocus_nm"].
    as_sequence=False -> one 2D file per image, like your 'aligned-and-averaged'
                         file, named <stem>_df<defocus>A.nhdf, with the defocus
                         also stored (C10, in metres, like your real data) at
                         metadata["instrument"]["defocus"].

    Returns the list of paths written.
    """
    arr = np.asarray(images.array if hasattr(images, "array") else images).astype(np.float32)
    defoci_nm = np.atleast_1d(np.asarray(defoci_nm, dtype=float))
    if arr.ndim == 2:
        arr = arr[None]
    assert arr.shape[0] == len(defoci_nm), "need one defocus value per image"

    # Pixel size in nm (abTEM works in Angstrom). Use the real post-interpolation value.
    sampling_ang = float(images.sampling[0]) if hasattr(images, "sampling") else cfg.final_sampling
    scale_nm = sampling_ang / 10.0
    height, width = arr.shape[-2:]
    now = datetime.datetime.now().replace(microsecond=0).isoformat()

    def spatial_cals():
        return [{"offset": 0.0, "scale": scale_nm, "units": "nm"},
                {"offset": 0.0, "scale": scale_nm, "units": "nm"}]

    def make_properties(data, is_seq, instrument, sim):
        cals = ([{"offset": 0.0, "scale": 1.0, "units": ""}] if is_seq else []) + spatial_cals()
        return {
            "type": "data-item",
            "uuid": str(uuid.uuid4()),
            "created": now,
            "data_modified": now,
            "data_shape": list(data.shape),
            "data_dtype": "float32",
            "is_sequence": is_seq,
            "collection_dimension_count": 0,
            "datum_dimension_count": 2,
            "intensity_calibration": {"offset": 0.0, "scale": 1.0, "units": ""},
            "dimensional_calibrations": cals,
            "title": title,
            "category": "persistent",
            "version": 13,
            "metadata": {
                "instrument": instrument,
                "scan": {"fov_nm": [height * scale_nm, width * scale_nm]},
                "simulation": sim,
            },
        }

    sim_common = {
        "software": f"abTEM {abtem.__version__}",
        "config": _json_safe(asdict(cfg)),
        "defocus_convention": "Krivanek C10 in nm; negative = underfocus (focus inside the sample)",
        "aberrations": {"C12_nm": cfg.c12_nm, "phi12_deg": cfg.phi12_deg,
                        "astigmatism_convention": "Krivanek polar (as in abTEM): C12 magnitude, phi12 angle"},
        "background_noise_std_electrons_per_pixel": cfg.background_noise_std,
    }

    def write(path_, data, props):
        with h5py.File(path_, "w") as f:
            ds = f.create_group("data").create_dataset("0", data=data)
            ds.attrs["properties"] = json.dumps(props)

    path = Path(path)
    written = []
    if as_sequence:
        props = make_properties(
            arr, True,
            {"high_tension": cfg.energy_ev},
            {**sim_common, "defocus_nm": _json_safe(defoci_nm)},
        )
        write(path.with_suffix(".nhdf"), arr, props)
        written.append(path.with_suffix(".nhdf"))
    else:
        for img, d in zip(arr, defoci_nm):
            props = make_properties(
                img, False,
                {"high_tension": cfg.energy_ev, "defocus": float(d) * 1e-9},   # C10 in metres, like your real data
                {**sim_common, "defocus_nm": float(d)},
            )
            props["title"] = f"{title} (C10 {d:+.2f} nm)"
            out = path.with_name(f"{path.stem}_df{d:+.2f}nm.nhdf")
            write(out, img, props)
            written.append(out)
    return written


# ----------------------------------------------------------------------
# One-call driver
# ----------------------------------------------------------------------

def run_through_focus(cfg: SimConfig, defocus_values_nm, out_path="haadf_through_focus",
                      formats=("npz", "nhdf"), nhdf_as_sequence=True, save_zarr_too=False):
    """
    Simulate -> post-process -> save. `out_path` is a file stem (an extension is ignored).
    defocus_values_nm: Krivanek C10 values in nm (negative = underfocus).
    formats: any of "npz" (PyTorch-friendly arrays) and "nhdf" (Nion Swift).
    """
    atoms = build_structure(cfg)
    potential = make_potential(atoms, cfg)

    raw = simulate_haadf_series(potential, defocus_values_nm, cfg)   # noise-free, one cell
    final = postprocess(raw, cfg)                                     # training-ready

    stem = Path(out_path).with_suffix("")
    if "npz" in formats:
        arr = save_npz(final, defocus_values_nm, str(stem) + ".npz", cfg)
        print(f"Saved {arr.shape[0]} images {arr.shape[1:]} -> {stem}.npz")
    if "nhdf" in formats:
        for p in save_nhdf(final, defocus_values_nm, stem, cfg,
                           title="Simulated HAADF SrTiO3", as_sequence=nhdf_as_sequence):
            print(f"Saved Nion Swift file -> {p}")
    if save_zarr_too:
        save_zarr(final, str(stem) + ".zarr.zip")
    return final, np.asarray(defocus_values_nm)


if __name__ == "__main__":
    # Start with quick_test=True; switch to False for the full 5x5x40 / 10-config run
    # (much slower on CPU -- ideal for the GPU machine).
    cfg = SimConfig(quick_test=True)
    run_through_focus(cfg, np.linspace(-15, 15, 7), "srtio3_haadf_demo")   # C10 in nm
