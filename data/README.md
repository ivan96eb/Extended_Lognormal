# data/

Exact copies of the two derived inputs that `build_training_set.py` reads besides the Gower St sims, their
cosmology table and the DES Y3 n(z). With these two files and `environment.yml`, the training set
`training_data_G3_hmcode_corrected` is reproduced bit for bit from those three sources (checked for ID 44 on
2026-12-14: the rebuilt `cosmo_044.npz`, and its row of the stacked file, are identical to the originals).

These are backups: the code reads the originals on `/spiff` (`gptg/config.py`). To use the copies, point
`PW_PATH` and `CORRECTION_PATH` in `gptg/config.py` at them.

| File | What | Copy of | sha256 |
|---|---|---|---|
| `pixwin_Nside_256.npy` | Empirical effective pixel window W_ell of the Nside-256 mocks (pixelization + aliasing), ell = 0..767 | `config.PW_PATH` | `2c98e36819dfcb1d36fc4429c0582cc737cfefbb000b0ebc4210b7995031368e` |
| `hmcode_correction.npz` | Per-cosmology correction b(ell; theta) of the theory model `'hmcode_corrected'` (a trained `gptg.cl_correction.ClCorrection`) | `config.CORRECTION_PATH` | `1ca55d8ecc56130c479a913ef142adc21d1d2275db4f56739d19fc40c3364cb7` |

Regenerating them:

- `pixwin_Nside_256.npy`: `python make_pixel_window.py --nside 256` (ID 44, bin 1). Not bit for bit: the original
  was made by `archive/get_pixwin.ipynb` from an unseeded Gaussian field. A rerun agrees within the noise of one
  realization (band means within 0.064% for ell <= 512, 0.15% at worst; 2026-12-14).
- `hmcode_correction.npz`: `python make_cl_correction.py` (~70 min). Agrees to ~1e-8: training on the original
  caches gives this file bit for bit, and the recomputed sim spectra are bitwise; the recomputed HMcode spectra
  differ from the original cache by <= 1e-8 for some IDs (a last-bit difference in Omega_b amplified by CAMB).
