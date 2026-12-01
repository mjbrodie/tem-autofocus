# data/

Put your structure file here (for example `SrTiO3.cif`); `.cif` files are tracked by git.
Everything `generate_dataset.py` writes (for example `data/train1/`) is ignored by git because it is large and
can be regenerated from the settings in each run's `manifest.json`.
