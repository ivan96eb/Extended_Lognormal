# archive/

These files made input files that the current route still reads. They are kept as the record of how those
files were made. They are **not** maintained, and they do not run from this folder: they import the old
`fitter/` package (and `get_pixwin.ipynb` also imports `utils.pixwin`) from the repository root.

| File | Made | Read by |
|---|---|---|
| `get_pixwin.ipynb` (+ `pixwin.py`, its helper, formerly `utils/pixwin.py`) | `pixel_window_functions/pixwin_Nside_256.npy`: the empirical effective pixel window (pixelization + aliasing; Nside-4096 Gaussian field, bin-1 spectrum, ud_graded to 256) | `gptg.config.PW_PATH` -> `gptg.mocks.pixel_window` (current route) |
| `get_ps_from_sims.py` | `noisy_cls_gowerst_fixed_mnu.npy`: anafast C_ell of kappa_hr (Nside 1024) per Gower St ID | `theory_cl_vs_sims.ipynb`; the sim spectra behind `bias.npy` |
| `bias_ccl_cls_to_match_sims.ipynb` | `photo_z_derivatives/bias.npy`: sim / CCL-halofit C_ell ratio | `gptg.config.BIAS_PATH`, only for the legacy theory `THEORY_MODEL = 'halofit_bias'` (older training sets) |

`make_pixel_window.py` (repository root) is the maintained, seeded version of `get_pixwin.ipynb`; use it to make a
new window. `get_pixwin.ipynb` stays here because it made the file in use (unseeded, so not reproducible bit for bit).

## To rerun one

Check out a commit that still has `fitter/` and these files at their original paths, and run from the root:

```bash
git checkout 86729e4      # last commit before archive/: files at the root, utils/pixwin.py, fitter/ present
```
