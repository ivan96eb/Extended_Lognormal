# Extended_Lognormal: G3 mocks of the Gower St convergence maps

Gaussianized mocks of the Gower St weak-lensing convergence with the G3 point transformation (Generalized Point
Transformation of Gaussians, [arXiv:2411.04759](https://arxiv.org/abs/2411.04759)), and the KaRMMa training data
built from them.

For every Gower St simulation, the mocks are tuned to look like the simulation's convergence map as KaRMMa sees it
(Nside 1024 -> pixel average to Nside 256 -> low-pass to ell <= 2 Nside), at the simulation's cosmology and at any
photo-z shift Delta z. The training data are the G3 parameters and the Gaussian C_ell of each simulation, with
their second-order Taylor expansion in Delta z.

## Layout

| Path | What it is |
|---|---|
| `gptg/` | The package: sims, theory C_ell, G3 transform, forward model (mocks), calibration, Taylor expansion. Module list in `gptg/__init__.py`; all paths and route settings in `gptg/config.py`. |
| `build_training_set.py` | Runs every sim through the route and stacks the result into the file KaRMMa reads. |
| `single_sim.ipynb` | One sim through exactly what the builder does, step by step, with plots. Re-run it after any change to `gptg/` or `config.py`, before rebuilding all sims. |
| `make_pixel_window.py` | Makes the empirical effective pixel window the mocks apply (pixelization + aliasing). |
| `cl_correction.ipynb` | The study behind the per-cosmology correction b(ell; theta) of the HMcode2020 C_ell (theory `'hmcode_corrected'`). |
| `make_cl_correction.py` | Remakes that correction's file from the sims (spectra cached per sim; training in `gptg.cl_correction`). Never overwrites the file in use. |
| `theory_cl_vs_sims.ipynb` | Theory C_ell (halofit, HMcode2020) against the C_ell measured on the sims. |
| `make_coverage_data_nolowpass.py`, `make_coverage_data_lowpass_after.py` | Data for KaRMMa coverage tests (shear without low-pass; low-pass after noise and mask) and their run folders. |
| `data/` | Exact copies of the two derived inputs (pixel window, C_ell correction), with checksums and how to regenerate them; see `data/README.md`. |
| `environment.yml` | The conda environment the training data were built with (exact versions and builds). |
| `archive/` | Code that made input files still in use (old window, sim C_ell, `bias.npy`). Not maintained; see `archive/README.md`. |
| `utils/emu_g3.py` | G3 parameter emulator. Temporary: it moves to the KaRMMa repository. |

`gptg` also has exploratory code that the builder does not use: NLA intrinsic alignments
(`GowerStSim.kappa_ia`), shear and shape noise (`gptg/shear.py`), and source clustering (`gptg/source_clustering.py`).

## Usage

Environment: `ccl-env-dev` (pyccl 3.2.1, healpy, numpy, scipy, h5py; torch for the emulator); recreate it with
`conda env create -f environment.yml`. The inputs (sims, n(z), pixel window, C_ell correction) are read from the
`/spiff` paths in `gptg/config.py`.

Reproducibility: the only external inputs are the Gower St sims (`SIM_DIR`), their cosmology table (`COSMO_PATH`)
and the DES Y3 n(z) (`NZ_PATH`). The pixel window and the C_ell correction are derived from them; exact copies are
in `data/` (backups: `config.py` reads the `/spiff` originals). With those and `environment.yml`,
`build_training_set.py` reproduces the training set bit for bit (checked for ID 44).

```bash
python build_training_set.py                  # all sims; safe to re-run, skips what is done
python build_training_set.py --ids 44 107     # a subset
python build_training_set.py stack            # after all sims are done: the single file KaRMMa reads
python make_pixel_window.py --nside 256       # a new window; never overwrites the one in use
python make_cl_correction.py                  # a new C_ell correction (~70 min); never overwrites the one in use
```

Theory C_ell: `'hmcode_corrected'` is the default (`gptg/config.py`, `THEORY_MODEL`); `'halofit_bias'` is kept to
reproduce the older training sets.

### From scratch

Everything the training set needs, from the three external inputs only:

0. Create the environment (`conda env create -f environment.yml`) and set `SIM_DIR`, `COSMO_PATH` and `NZ_PATH` in
   `gptg/config.py`: every script reads them.
1. `python make_pixel_window.py`: the window (Nside 256, ID 44, bin 1, seed 44; ~1 min, ~7 GB). It writes
   `pixwin_Nside_256_id44_bin1_seed44.npy` in the folder of `PW_PATH` (or `--out`).
2. `python make_cl_correction.py`: the C_ell correction (~70 min). It writes `hmcode_correction_remade.npz` in the
   folder of `CORRECTION_PATH` (or `--out`). Independent of step 1 (the correction uses healpy's Nside-1024 window).
3. Point `PW_PATH` and `CORRECTION_PATH` in `gptg/config.py` at the two new files. The scripts never overwrite the
   files in use, so without this the builder reads the old ones.
4. Optional, recommended: `single_sim.ipynb` on one ID (~5 min), to check the route end to end.
5. `python build_training_set.py`: one file per sim (~4 min and 15 GB each, ~13 h for the 192 in sequence; safe to
   re-run; 19 sims fail). The output folder is `OUTPUT_DIR` in `build_training_set.py`, or `--outdir`.
6. `python build_training_set.py stack` (same `--outdir`): the single file KaRMMa reads.

All steps are deterministic except the window (the original was drawn without a seed): a new window differs from
`data/pixwin_Nside_256.npy` by <= 0.06% at ell <= 512, so the training set comes out very close to the current
one, not identical. For the current set bit for bit, skip step 1 and point `PW_PATH` at `data/pixwin_Nside_256.npy`.
The correction of step 2 agrees with `data/hmcode_correction.npz` to ~1e-8, so either can be used.

## The route

1. kappa of each tomographic bin from the simulation's density shells (Born approximation, Nside 1024).
2. Fit the G3 parameters to the band-limited map; the variance is fixed by the theory C_ell.
3. Gaussian C_ell from the theory C_ell through the G3 transform (via the correlation functions).
4. Calibrate (a, b) so that the low-passed mocks have the one-point PDF of the simulation's low-passed map.
5. Taylor coefficients in Delta z by finite differences.

Details are in the docstrings of `gptg/training.py`, `gptg/mocks.py` and `gptg/calibrate.py`.
