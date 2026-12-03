# TEM Autofocus: simulate STEM-HAADF data, train a focus estimator

Goal: estimate the focus (C10) of a Nion STEM (HAADF) image from the image alone, using a neural
network trained on abTEM simulations of your own crystal. The reference is fixed by definition:
the sample is stationary and C10 = 0 is the middle of the sample. Target microscope settings in the code:
**80 kV, 35 mrad probe semi-angle, HAADF detector 90-200 mrad.**

This is scaffolding to build on. The simulated images have not yet been compared with real
Nion data, so nothing here should be trusted on the instrument until that check is done.

## What each file does

| File | Role |
|---|---|
| `abtem_haadf_save.py` | The abTEM physics: build atoms, frozen phonons, potential, probe, scan, HAADF detector, and the post-processing (tile, resize, blur, rotate, noise). Called by `generate_dataset.py`. |
| `generate_dataset.py` | **Makes the training set.** Many random samples, each a through-focus series with labels. See the next section. |
| `haadf_dataset.py` | PyTorch loader for the folder `generate_dataset.py` writes (splits, augmentation). |
| `model.py` | `FocusNet`, a small CNN that predicts |C10| (distance from the middle of the sample) from one image. |
| `train.py` | Trains FocusNet, keeps the best checkpoint (`focusnet.pt`). |
| `evaluate.py` | Grades a checkpoint on a split; plots predicted vs true distance. |
| `predict.py` | Runs a trained model on a new image, stack or Nion `.nhdf` file. |
| `inspect_dataset.py` | Contact sheet of several samples (`--n-samples`, `--out`). |
| `view_sample.py` | Draws the images of ONE sample: `python view_sample.py data/<run>/sample_000000.npz` |
| `check_sample.py` | Prints one sample's contrast curve and labels as tables: `python check_sample.py data/<run>/sample_000000.npz` |
| `compare_hardware.py` | Benchmarks a machine (memory speed, arithmetic, FFTs, a small real simulation, CPU vs GPU). Run on each computer and compare the reports. |
| `check_gpu.py`, `environment.yml` | GPU check and the conda environment (`tem-autofocus`). |

Run everything inside the `tem-autofocus` conda environment (Anaconda Prompt on Windows).

## How `generate_dataset.py` makes one sample

Each sample is one random specimen plus a through-focus series. Per sample, in order:

1. **Draw the specimen.** A structure (from the library, or your own `--cif`), a thickness
   (uniform in `--thickness-nm MIN MAX`, then rounded to whole unit cells, so for SrTiO3 it is
   a multiple of 0.3905 nm), an in-plane rotation, a vibration size, and a dose.
2. **Build the block of atoms.** The unit cell is repeated sideways until the simulation cell is at
   least `--min-lateral` Angstrom wide, and downward until it reaches the thickness. This is a
   perfect, unshifted crystal. (SrTiO3: 5 atoms per cell; a 4x4x10 block has 800 atoms.)
3. **Frozen phonons.** abTEM shifts every atom independently by a random Gaussian displacement
   (standard deviation sigma, 0.04-0.12 Angstrom, one value per sample), `--num-configs` times
   with different random shifts. The final image is the average over those configurations.
4. **Choose the focus values (C10).** See "The C10 convention" below.
5. **Simulate.** abTEM cuts the atoms into ~2 Angstrom slices (it adjusts the thickness to divide the
   block evenly; for SrTiO3 this is 1.9525 Angstrom, one atomic plane per slice) and turns each into a
   2D potential map. For each C10 value, a probe (80 kV, 35 mrad, that C10) is scanned across ONE
   unit cell, passed through all slices, and the annular detector (90-200 mrad) records the signal
   at each position. One clean image per focus value. All focus values go to abTEM in a single call.
6. **Label and keep.** Each image's label is its C10 (nothing is estimated); images with |C10| <= `--max-defocus-nm` are kept. The contrast curve is saved as a diagnostic only.
7. **Post-process into microscope-like images.** Tile the scanned cell, resize to 0.3125 Angstrom/pixel,
   blur (0.5 Angstrom), rotate and crop to `--image-size` (default 128 px), add Poisson shot noise at the
   sample's dose, then Gaussian background noise (`background_noise_std = 1` electron per pixel).
8. **Save** `sample_XXXXXX.npz` and, at the end of the run, `manifest.json`.

### Where the randomness comes from

Every sample has its own random generator seeded from `(--seed, sample index)`, so a run is reproducible
and resumable.

| What | How | Happens |
|---|---|---|
| Structure | random pick from the library | before abTEM |
| Thickness | uniform in range, rounded to whole cells | before abTEM |
| Focus values | base grid plus jitter of up to +/-0.25 of a step | before abTEM |
| Vibration pattern (phonons) | Gaussian shifts, sigma uniform 0.04-0.12 Angstrom, own `phonon_seed` | inside abTEM (we choose sigma and seed) |
| Rotation | uniform 0-360 degrees | after abTEM |
| Dose | `--dose` times a log-uniform factor 0.5-2 | after abTEM |
| Field of view / pixel size | with `--fov-cells MIN MAX`: uniform in that range, own random stream (default: fixed) | after abTEM |
| Noise | Poisson + Gaussian, own `noise_seed` | after abTEM |
| Train/val/test split | separate random stream, about 80/10/10, by whole sample | when `manifest.json` is written |

Not randomised: voltage, probe aperture, detector angles, astigmatism (fixed at zero), blur, background noise
level, where the scan starts in the cell, and (unless you pass `--fov-cells`) the pixel size.

### The C10 convention

C10 is defocus in nm (Krivanek notation). It sets the depth at which the beam is narrowest; it does
not move the sample or the scan.

* **The sample is stationary, and C10 = 0 is the middle of the sample by definition.** Positive = focus
  above the middle, negative = deeper. The entrance surface is at +thickness/2 and the exit surface at
  -thickness/2. (abTEM itself measures C10 from the entrance surface; the code shifts by thickness/2 before
  calling it, and records `c10_origin: "mid_sample"` in the manifest.)
* **The scan window** is `+/-(R + half a step)` with `R = --max-defocus-nm` (default 15). It does not depend
  on the thickness, because the reference is fixed.
* **The grid** runs from -(R + pad) to +(R + pad) in steps of `--defocus-step` (default 2 nm), then each
  value is nudged by a random amount of up to +/-0.25 step, so values are never round and differ between
  samples.

### Labels

* **There is no best-focus label.** The label of each image is its own C10 in nm, exactly the number that was
  simulated. Nothing is estimated from the images.
* **Kept images**: those with |C10| <= `--max-defocus-nm` (R), so labels lie in [-R, +R] for every sample.
  Samples with fewer than `--min-images` (default 6) kept images are skipped and logged.
* **Training target** (`train.py`): by default |C10| / R (the unsigned distance from the middle of the
  sample). A single image cannot reliably say which side it is on, since images at +d and -d look alike.
  `--target signed` trains on C10 with its sign; expect it to struggle for that reason.
* **Contrast curve (diagnostic only).** Each noise-free image's std/mean is saved as `grid_contrast`, and a
  parabola fit of its peak as `contrast_peak_c10_nm` in the manifest (None if the peak is at the edge of the
  scan). It never changes a label or removes an image. Use `check_sample.py` or `inspect_dataset.py` to see
  how far the sharpest image sits from C10 = 0. In the first 20 thin SrTiO3 samples it was within about 1 nm,
  but for thicker samples it may not be, and then the label is "distance from the middle of the sample", not
  "distance from the sharpest image".

### What is in a sample file

`sample_XXXXXX.npz` holds: `images` (N, H, W), `labels_nm` and `c10_nm` (identical) for the kept images,
`image_names` (one name per kept image, like `SrTiO3_Sample 0_C10=-2.23`), `grid_c10_nm` and `grid_contrast` for every scanned value, and `meta_json` (structure, thickness,
rotation, sigma, dose, repetitions, `contrast_peak_c10_nm`, split, `c10_origin`).
Data generated before 1 Dec 2026 used a best-focus label (C10 minus a fitted contrast peak) and a thickness-
dependent window. Those files have a different label meaning; do not mix them with new files, regenerate.

### Useful flags

| Flag | Default | Meaning |
|---|---|---|
| `--out` | required | output folder (existing samples in it are skipped) |
| `--n-samples` | 50 | how many samples |
| `--thickness-nm MIN MAX` | library range (2-12 nm) | thickness range for every 3D structure; give two numbers |
| `--max-defocus-nm` | 15 | R: keep images with abs(C10) <= R; window is +/-R |
| `--defocus-step` | 2.0 | nm between focus values (before jitter) |
| `--num-configs` | 3 | frozen-phonon configurations (cost scales with this) |
| `--sampling` | 0.06 | potential sampling, Angstrom |
| `--min-lateral` | 12 | minimum cell width, Angstrom (use more for thick samples) |
| `--dose` | 1e5 | base dose, e-/Angstrom^2 |
| `--image-size` | 128 | output pixels |
| `--fov-cells MIN MAX` | off | field of view in unit cells across the image, drawn per sample (e.g. `7 15`). The image stays `--image-size` pixels, so the pixel size changes (7 cells = 0.21 A/px, 15 cells = 0.46 A/px for SrTiO3). Default is one fixed pixel size (0.3125 A, about 10 cells). The dose is per area, so larger pixels are less noisy. |
| `--cif` | | add your own structure file (name = file stem) |
| `--structures` | all | restrict to some names (e.g. `SrTiO3`) |
| `--holdout` | | keep a structure out of training as `test_unseen` |
| `--save-images` | off | also write one PNG per image to `OUT/images/`, named like `SrTiO3_Sample 0_C10=-2.23.png` |
| `--progress` | off | live progress bar within a sample |
| `--device` | cpu | `gpu` if available |
| `--max-batch` | auto | probe positions propagated at once; a smaller integer (e.g. 8) uses less GPU memory. Does not change the images. |
| `--quick` | off | tiny, fast settings for testing the plumbing |

### Cost (rough, measured)

Time per sample is roughly a fixed overhead plus about (number of focus values) x (number of 2 Angstrom
slices) x (cell area) x (number of configs). A 3.9 nm sample with 3 configurations, step 2 nm, lateral 12
and sampling 0.06 took about 5.5 minutes on a laptop CPU. Thickness is the main driver: samples of tens
of nm take hours each on CPU. Time one sample before launching many.

## Workflow

```bash
# 1. generate a small test set from your own structure (3.9 nm-ish samples)
python generate_dataset.py --out data/test1 --n-samples 3 --cif data/SrTiO3.cif --structures SrTiO3 --thickness-nm 2 5

# 2. look at it
python check_sample.py data/test1/sample_000000.npz     # contrast curve + labels as numbers
python view_sample.py  data/test1/sample_000000.npz     # the images
python inspect_dataset.py data/test1 --out preview.png  # contact sheet

# 3. train (prints the "always guess" baseline it must beat)
python train.py --data-dir data/test1 --epochs 50 --batch-size 16

# 4. grade on images it never trained on
python evaluate.py --checkpoint focusnet.pt --data-dir data/test1 --split val
```

Rerun the generate command with a larger `--n-samples` to extend a run (finished samples are skipped).
To hold out a whole structure: `python generate_dataset.py --out data/test1 --manifest-only --holdout CeO2`,
then `evaluate.py --split test_unseen`.

### Using the model on a real image

```bash
python predict.py --checkpoint focusnet.pt --data-dir data/test1 --input myimage.nhdf
```

The output is the estimated |C10| in nm: the unsigned distance from the reference focus (the middle of the
sample, C10 = 0, as defined above). It is only meaningful for images like the training data (same kind
of specimen, pixel size, noise level, inside the trained range). Agreement between patches is necessary
but not sufficient: a model shown an unfamiliar specimen can be consistently wrong.

To validate on real data, record a through-focus series on the microscope with known lens steps. The
predicted distance should trace a "V" against the lens setting. Its minimum marks where the model thinks
the focus is at the middle of the sample; compare that with where you judge the image sharpest.

## Known limitations

1. **Not yet compared with real Nion data.** The multislice physics is standard, but the aberrations,
   probe shape, detector response, noise and drift of your instrument are not modelled beyond the
   settings above. Validate with a real through-focus series first.
2. **C10 = 0 is a definition, not the sharpest image.** The reference is the middle of the sample. The
   sharpest image sits within about 1 nm of it in the first thin samples, but there is no guarantee, and for
   thick samples it may not. Check `grid_contrast` (`check_sample.py`) before trusting what the label means.
3. **A real microscope has no "middle of the sample" readout.** The lens C10 value on the Nion has its own
   arbitrary zero. The model's output is relative to the sample, so use it as a correction (a change in C10),
   not as an absolute lens setting.
4. **Thin samples only so far.** Thick (50-100 nm) simulation is slow, and the contrast curve may be broad
   there, so "middle of the sample" and "sharpest" may disagree by several nm.
5. **Sign ambiguity.** One image cannot reliably tell over- from under-focus, so the model predicts a
   distance. In practice use two or three images at known lens offsets and pick the setting where the
   predicted distance is smallest.
6. **Images are tilings of one scanned cell.** The same cell repeats across the image, unlike a real
   crystal where every cell differs.
7. **Per-image normalisation.** The loader normalises each image to zero mean and unit std, because
   detector gain varies. Absolute brightness is not used.

## Conventions (Nion / Krivanek notation)

```
chi(k, phi) = (2*pi/lambda) * sum_nm  C_nm/(n+1) * (k*lambda)^(n+1) * cos(m*(phi - phi_nm))
```

| Symbol | Meaning | Units in this code |
|---|---|---|
| `C10` | defocus (**negative = deeper / underfocus**) | **nm** |
| `C12`, `phi12` | two-fold astigmatism magnitude and angle | **nm**, **degrees** (fixed at 0) |
| `C30` | spherical aberration Cs | mm |

* Defocus and astigmatism are in nm everywhere (`max_defocus_nm`, `--max-defocus-nm`, `c12_nm`).
  Pixel size, blur and slice thickness are in Angstrom.
* `abtem_haadf_save.py` uses abTEM's convention (C10 from the entrance surface); `generate_dataset.py`
  applies the mid-sample shift before calling it.
* Not verified: the direction of `phi12` against your instrument's readout. Nion may report astigmatism
  as Cartesian components (C12.a / C12.b); check a known value before converting.
