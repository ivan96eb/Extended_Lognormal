"""
Make the per-cosmology correction b(ell; theta) of the theory model 'hmcode_corrected' (gptg.theory.correction
reads it from config.CORRECTION_PATH): HMcode2020 C_ell times b matches the Gower St sims' C_ell.

    1. for every sim: C_sim = C_ell of kappa_hr (gptg.sims.GowerStSim, Nside 1024, Delta z = 0), auto and cross,
       measured with map2alm + alm2cl up to ELLMAX (= healpy's anafast)
    2. for every sim: C_th = Theory(params, 'hmcode_kappa'), the uncorrected HMcode2020 convergence C_ell
    3. train b on the auto spectra of C_sim / (C_th W^2), W = hp.pixwin(1024) (gptg.cl_correction.train_cl_correction:
       log ell bands, B-spline smoothing, PCA over sims, quadratic in theta = (Omega_m, S8, w, omega_b, h, n_s))

Steps 1-2 are cached per sim in <cache>/spectra_<ID>.npz, so an interrupted run resumes where it stopped and the
training can be redone without the sims. cl_correction.ipynb is the study that chose the training settings
(L_MIN, N_BANDS, N_KNOTS, N_PC below) and checks the result; this script only remakes the file.

The file in use (config.CORRECTION_PATH, Dec 2026) was trained in cl_correction.ipynb from two older caches,
noisy_cls_gowerst_fixed_mnu.npy (sims) and cl_theory_comparison/theory_cl_<ID>.npz (theory). Checked: step 3 on
those two caches gives that file bit for bit; steps 1-2 give the sim spectra bit for bit (IDs 10, 44: every pair;
10 IDs of cl_correction.ipynb step 7: autos) and the theory autos to <= 2e-8. The theory crosses differ at
ell <= 100 (up to 5% at ell < 10): the old cache has exact crosses, Theory has Limber x sqrt(R_i R_j) (see its
docstring). Only the autos enter the training.

This script never overwrites config.CORRECTION_PATH, nor any existing file: whether a new correction replaces
the one in use is a separate decision (then point config.CORRECTION_PATH at it).

Usage:
    python make_cl_correction.py                              # all sims, then train; writes --out
    python make_cl_correction.py --ids 10 44 --spectra-only   # cache the spectra of two sims, no training
    python make_cl_correction.py --cache /path/spectra --out /path/hmcode_correction_test.npz

Cost: ~22 s per sim and 15 GB of memory (IDs 10, 44), so ~70 min for the 191 sims (the full run not yet done).
"""
import os
import time
import argparse
import numpy as np
import healpy as hp

from gptg.config import CORRECTION_PATH
from gptg.nz import load_nz
from gptg.sims import GowerStSim, cosmology_params
from gptg.theory import Theory
from gptg.cl_correction import train_cl_correction

N_BINS   = 4
ELLMAX   = 895            # ell range of the correction (that of the file in use)
NSIDE_HR = 1024           # resolution of kappa_hr; its healpy window is divided out in the fit
IDS      = range(1, 193)  # the Gower St sims with fixed m_nu
EXCLUDE  = (85,)          # failed in the run that made noisy_cls_gowerst_fixed_mnu.npy (failed_GWst_ids.npy), so
                          # the file in use was trained without it; cause not diagnosed (its shells reach z = 3.16,
                          # beyond GowerStSim.Z_GRID's 3)
# training settings chosen in cl_correction.ipynb (= train_cl_correction's defaults)
L_MIN, N_BANDS, N_KNOTS, N_PC = 20, 24, 4, 2

OUT_DIR = os.path.dirname(CORRECTION_PATH)


def sim_cl(ID, nz):
    """C_ell of kappa_hr of sim ID, every pair of bins: (n_bins, n_bins, ELLMAX + 1)."""
    kappa = GowerStSim(ID, nz).kappa_hr()
    alm   = [hp.map2alm(k, lmax=ELLMAX) for k in kappa]
    cl    = np.zeros((len(nz), len(nz), ELLMAX + 1))
    for i in range(len(nz)):
        for j in range(i + 1):
            cl[i, j] = cl[j, i] = hp.alm2cl(alm[i], alm[j])
    return cl


def theta_of(ID):
    """(Omega_m, S8, w, omega_b, h, n_s) of sim ID: the parameters the correction is quadratic in."""
    theta = cosmology_params(ID)[:6].copy()
    theta[1] *= np.sqrt(theta[0] / 0.3)
    return theta


def spectra(ID, nz, cache):
    """(C_sim, C_th) of sim ID, each (n_bins, n_bins, ELLMAX + 1); computed once, then read from the cache."""
    fname = os.path.join(cache, f'spectra_{ID:03d}.npz')
    if os.path.exists(fname):
        with np.load(fname) as f:
            return f['cl_sim'], f['cl_theory']
    t0  = time.time()
    cs  = sim_cl(ID, nz)
    ct  = Theory(cosmology_params(ID), 'hmcode_kappa')(nz, ELLMAX)
    np.savez(fname, cl_sim=cs, cl_theory=ct, ellmax=ELLMAX, nside_hr=NSIDE_HR)
    print(f'  ID {ID}: {time.time() - t0:.0f} s', flush=True)
    return cs, ct


def main():
    p = argparse.ArgumentParser(description="Remake the C_ell correction of the theory model 'hmcode_corrected'.")
    p.add_argument('--ids', type=int, nargs='+', default=None, help='sims to use (default: 1-192 minus --exclude)')
    p.add_argument('--exclude', type=int, nargs='*', default=list(EXCLUDE), help=f'sims left out (default: {EXCLUDE})')
    p.add_argument('--cache', default=os.path.join(OUT_DIR, 'spectra'), help='directory of the per-sim spectra')
    p.add_argument('--out', default=os.path.join(OUT_DIR, 'hmcode_correction_remade.npz'),
                   help='where to save the trained correction (must not exist)')
    p.add_argument('--spectra-only', action='store_true', help='compute and cache the spectra, do not train')
    a = p.parse_args()

    ids = [ID for ID in (a.ids if a.ids is not None else IDS) if ID not in a.exclude]
    out = os.path.abspath(a.out)
    if not a.spectra_only:
        if out == os.path.abspath(CORRECTION_PATH):
            raise SystemExit(f'refusing to overwrite config.CORRECTION_PATH ({CORRECTION_PATH})')
        if os.path.exists(out):
            raise SystemExit(f'{out} exists; give another --out')
    os.makedirs(a.cache, exist_ok=True)

    nz = load_nz(N_BINS)
    print(f'{len(ids)} sims, ell <= {ELLMAX}; spectra cached in {a.cache}', flush=True)
    cl = [spectra(ID, nz, a.cache) for ID in ids]
    if a.spectra_only:
        return

    cl_sim    = np.array([c[0] for c in cl])
    cl_theory = np.array([c[1] for c in cl])
    theta     = np.array([theta_of(ID) for ID in ids])
    corr = train_cl_correction(cl_theory, cl_sim, hp.pixwin(NSIDE_HR)[:ELLMAX + 1], theta,
                               l_min=L_MIN, n_bands=N_BANDS, n_knots=N_KNOTS, n_pc=N_PC)
    corr.save(out)
    print(f'saved {out}; to use it, point config.CORRECTION_PATH at it')


if __name__ == '__main__':
    main()
