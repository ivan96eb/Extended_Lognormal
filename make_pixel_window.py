"""
Make the empirical effective pixel window W_ell that the mocks apply (gptg.mocks.pixel_window reads it from
config.PW_PATH): pixelization at Nside plus the power that pixel averaging folds back from ell' > 3 Nside.

    1. theory C_ell (CCL, halofit) of one tomographic bin at one Gower St cosmology, ell <= 3 * NSIDE_HR - 1
    2. a Gaussian field with that C_ell at NSIDE_HR = 4096 (gptg.mocks.y_maps, seeded)
    3. ud_grade it to nside: pixel averaging, i.e. the pixel window and the aliasing of the field's power
    4. W_ell = sqrt(C_ell(degraded) / C_ell(high res)), both measured with anafast up to 3 nside - 1
    5. de-noise W_ell (gptg.mocks.smooth_window: average in N_ELLBIN log bins, linear interpolation)

W_ell is an a_lm factor (C_ell^pix = W_ell^2 C_ell), the convention of hp.pixwin. Its aliasing part depends on the
shape of the C_ell used (bin, cosmology); the file in use was made with bin 1 of ID 44.

Method and defaults as archive/get_pixwin.ipynb, which made the file in use (pixwin_Nside_256.npy). That notebook
drew its field without a seed, so that file cannot be reproduced bit for bit; a rerun agrees with it within the
noise of one realization.

This script never overwrites config.PW_PATH, nor any existing file: whether a new window replaces the one in use
is a separate decision (then point config.PW_PATH at it).

Writes
    <out>.npy          smoothed W_ell, ell = 0 .. 3 nside - 1 (the format gptg.mocks.pixel_window reads)
    <out>_noisy.npy    the measured W_ell before smoothing
    <out>.png          noisy vs smoothed vs healpy's hp.pixwin (unless --no-plot)

Usage:
    python make_pixel_window.py                          # Nside 256, ID 44, bin 1, seed 44
    python make_pixel_window.py --nside 128 --seed 7
    python make_pixel_window.py --id 107 --bin 4 --out /path/pixwin_test

Cost: one Nside-4096 Gaussian field with ell <= 12287 and anafast of it: ~1 min and 6.6 GB (Nside 256, 2026-12-14).
"""
import os
import time
import argparse
import numpy as np
import healpy as hp
import pyccl

from gptg.config import PW_PATH
from gptg.nz import load_nz
from gptg.sims import cosmology_params, ccl_cosmology
from gptg.mocks import y_maps, smooth_window

NSIDE_HR = 4096          # resolution of the Gaussian field before degrading
N_ELLBIN = 30            # log bins of the smoothing (as archive/get_pixwin.ipynb)
OUT_DIR  = os.path.dirname(PW_PATH)


def theory_cl(ID, tomo_bin, lmax):
    """CCL weak-lensing C_ell (n_bins = 1 shape (1, 1, lmax + 1)) of tomographic bin tomo_bin (1-indexed) at sim ID."""
    cosmo  = ccl_cosmology(cosmology_params(ID))
    nz     = load_nz(tomo_bin)[tomo_bin - 1]
    tracer = pyccl.WeakLensingTracer(cosmo, dndz=(nz[0], nz[1]))
    cl     = pyccl.angular_cl(cosmo, tracer, tracer, np.arange(lmax + 1))
    cl[:2] = 1e-20                        # ell = 0, 1: positive for the Cholesky factor (x_lm is 0 there anyway)
    return cl[None, None, :]


def measure_window(cl, nside, seed):
    """Noisy W_ell, ell = 0 .. 3 nside - 1: one seeded NSIDE_HR field, degraded to nside."""
    np.random.seed(seed)
    y_hr = y_maps(cl, NSIDE_HR, cl.shape[-1] - 1)[0]
    y_lr = hp.ud_grade(y_hr, nside)
    lmax = 3 * nside - 1
    return np.sqrt(hp.anafast(y_lr, lmax=lmax) / hp.anafast(y_hr, lmax=lmax))


def plot_window(w_noisy, w, nside, title, fname):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ell = np.arange(len(w))
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    hpw = hp.pixwin(nside, lmax=len(w) - 1)
    ax[0].plot(ell[2:], w_noisy[2:], lw=0.6, alpha=0.6, label='measured (noisy)')
    ax[0].plot(ell[2:], w[2:], label='measured, smoothed (saved)')
    ax[0].plot(ell[2:], hpw[2:], ls='--', label='healpy hp.pixwin (pixelization only)')
    ax[0].set_ylabel(r'$W_\ell$')
    ax[0].legend()
    ax[1].plot(ell[2:], w[2:] / hpw[2:] - 1)
    ax[1].axvline(2 * nside, color='gray', lw=0.8, ls=':', label=r'$\ell = 2N_{\rm side}$ (low-pass)')
    ax[1].set_ylabel(r'$W_\ell / W_\ell^{\rm healpy} - 1$')
    ax[1].set_xlabel(r'$\ell$')
    ax[1].legend()
    for a in ax:
        a.set_xscale('log')
    ax[0].set_title(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    plt.close(fig)


def main(nside, ID, tomo_bin, seed, out, plot):
    paths = {'w': out + '.npy', 'noisy': out + '_noisy.npy', 'png': out + '.png'}
    for p in [paths['w'], paths['noisy']] + ([paths['png']] if plot else []):
        if os.path.exists(p) or os.path.realpath(p) == os.path.realpath(PW_PATH):
            raise FileExistsError(f'{p} exists (or is config.PW_PATH): choose another --out')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    t0 = time.time()
    cl = theory_cl(ID, tomo_bin, 3 * NSIDE_HR - 1)
    print(f'theory C_ell, ID {ID} bin {tomo_bin}, ell <= {3 * NSIDE_HR - 1}: {time.time() - t0:.0f} s')
    w_noisy = measure_window(cl, nside, seed)
    print(f'field at Nside {NSIDE_HR} -> Nside {nside}, anafast: {time.time() - t0:.0f} s')
    w = smooth_window(w_noisy, N_ELLBIN)

    np.save(paths['w'], w)
    np.save(paths['noisy'], w_noisy)
    if plot:
        plot_window(w_noisy, w, nside, f'Empirical pixel window, Nside {NSIDE_HR} -> {nside} '
                                       f'(ID {ID}, bin {tomo_bin}, seed {seed})', paths['png'])
    print('wrote ' + ', '.join(paths[k] for k in (['w', 'noisy', 'png'] if plot else ['w', 'noisy'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nside', type=int, default=256, help='resolution the window is for (default 256)')
    parser.add_argument('--id', type=int, default=44, help='Gower St ID of the C_ell (default 44)')
    parser.add_argument('--bin', type=int, default=1, help='tomographic bin of the C_ell, 1-indexed (default 1)')
    parser.add_argument('--seed', type=int, default=None, help='seed of the Gaussian field (default: the ID)')
    parser.add_argument('--out', default=None,
                        help=f'output path without extension (default: {OUT_DIR}/pixwin_Nside_<nside>_id<ID>_bin<bin>_seed<seed>)')
    parser.add_argument('--no-plot', action='store_true', help='skip the diagnostic plot')
    a = parser.parse_args()
    seed = a.id if a.seed is None else a.seed
    out  = a.out or os.path.join(OUT_DIR, f'pixwin_Nside_{a.nside}_id{a.id}_bin{a.bin}_seed{seed}')
    main(a.nside, a.id, a.bin, seed, out, not a.no_plot)
