"""
Build the KaRMMa training data: for every Gower St sim, the G3 params and the Cholesky factor of the
Gaussian C_ell, with their second-order Taylor coefficients in the photo-z shifts Delta z, plus
diagnostic plots. The route is described in gptg/training.py.

Per ID this writes
    <outdir>/cosmo_{ID:03d}.npz          Taylor coefficients, calibration, cosmology, metadata
    <outdir>/plots/PDF_lin/<ID>.png      kappa PDF (linear y), kappa_lp_pix vs mocks, with residuals
    <outdir>/plots/PDF_log/<ID>.png      same, log y
    <outdir>/plots/Cls/<ID>.png          auto/cross C_ell of the mocks vs theory C_ell x effective window^2
The mocks of the plots use the calibrated params_fid and cl_G_fid at Delta z = 0.
'stack' concatenates all per-ID files into the single file KaRMMa reads.

Usage:
    python build_training_set.py                    # all IDs; safe to re-run, skips what is done
    python build_training_set.py --ids 44 107       # a subset
    python build_training_set.py stack              # after all IDs are done
    python build_training_set.py --theory hmcode_kappa --outdir /path/   # another theory C_ell (own outdir!)
"""
import os
import sys
import time
import argparse
import logging
import traceback
import warnings
import numpy as np
from scipy.integrate import IntegrationWarning
import matplotlib
matplotlib.use('Agg')

from gptg.config import (PW_PATH, N_BINS, NSIDE, GEN_LMAX, L_LP, ELLMAX, FIT_WEIGHTS, EPSILON, EPS_HESS,
                         THEORY_MODEL)
from gptg.nz import load_nz
from gptg.training import SimModel
from gptg.calibrate import Calibrator, N_CAL, CAL_SEED, CAL_PROBS
from gptg.taylor import taylor_coefficients
from gptg.g3 import g3_params
from gptg.mocks import mock, pixel_window
from gptg.plots import plot_pdf, plot_cls

warnings.filterwarnings('ignore', category=IntegrationWarning)   # shell integrals of the lensing kernel

# Route settings (N_BINS, NSIDE, GEN_LMAX, L_LP, ELLMAX, FIT_WEIGHTS, EPSILON, EPS_HESS, THEORY_MODEL): gptg/config.py
N_MOCKS    = 20                  # mocks per diagnostic plot
N_COSMO    = 192                 # Gower St IDs 1..192 (fixed m_nu)
OUTPUT_DIR = '/spiff/ivanespinoza/KaRMMa_data/photo_z_derivatives/training_data_G3_hmcode_corrected/'   # older sets: training_data_G3_old_weighted/ etc.

PLOT_NAMES = ['PDF_lin', 'PDF_log', 'Cls']
COSMO_PARAM_NAMES_RAW = ['Omega_m', 'sigma_8', 'w', 'Omega_b_h2', 'h', 'n_s', 'm_nu']
COSMO_PARAM_NAMES     = ['Om', 'S8', 'w', 'ob', 'h', 'ns']


def output_path(outdir, ID):
    return os.path.join(outdir, f'cosmo_{ID:03d}.npz')


def plot_paths(outdir, ID):
    return {name: os.path.join(outdir, 'plots', name, f'{ID}.png') for name in PLOT_NAMES}


def theta_S8(cosmo_raw):
    theta = cosmo_raw[:6].copy()
    theta[1] *= np.sqrt(theta[0] / 0.3)   # sigma8 -> S8
    return theta


def make_plots(ID, theta, params_fid, cl_G_fid, cl_NG, kappa_lp, pixwin, outdir):
    np.random.seed(ID)
    k_mocks   = np.array([mock(cl_G_fid, params_fid, NSIDE, GEN_LMAX, L_LP, pixwin) for _ in range(N_MOCKS)])
    cl_target = cl_NG[:, :, :L_LP + 1] * pixwin[:L_LP + 1]**2    # effective window: pixelization + the sims' aliasing
    title = (f'ID {ID}:  $\\Omega_m$={theta[0]:.3f}, $S_8$={theta[1]:.3f}, '
             f'$w$={theta[2]:.3f}, $\\omega_b$={theta[3]:.4f}, $h$={theta[4]:.3f}, $n_s$={theta[5]:.3f}')
    label = f'KaRMMa mocks, calibrated fit, low-passed to $\\ell \\leq {L_LP}$'
    fname = plot_paths(outdir, ID)
    plot_pdf(kappa_lp, k_mocks, False, title, fname['PDF_lin'], label)
    plot_pdf(kappa_lp, k_mocks, True,  title, fname['PDF_log'], label)
    plot_cls(k_mocks, cl_target, L_LP, title, fname['Cls'], label)


def process_one(ID, nz, pixwin, calibrator, outdir, theory_model):
    """Taylor coefficients and diagnostic plots for one sim (only what is missing)."""
    need_coeffs = not os.path.exists(output_path(outdir, ID))
    need_plots  = not all(os.path.exists(f) for f in plot_paths(outdir, ID).values())

    model = SimModel(ID, nz, theory_model, NSIDE, GEN_LMAX, L_LP, ELLMAX, FIT_WEIGHTS)
    theta = theta_S8(model.sim.cosmo_params)
    kappa_lp, cl_NG, ab_fit, var = model.fit_stage(np.zeros(N_BINS), reference=True)

    # calibration shift of (a, b) at Delta z = 0 (read back from the saved file if only the plots are missing)
    f_fit = f_cal = np.full(N_BINS, np.nan)
    if need_coeffs:
        f_fit, f_cal = model.calibrate(calibrator, kappa_lp, cl_NG, ab_fit, var, log=logging.info)
    else:
        with np.load(output_path(outdir, ID)) as f:
            model.delta = f['calib_delta']
    params_fit_fid       = np.array([g3_params(ab_fit[i], var[i]) for i in range(N_BINS)])
    params_fid, cl_G_fid = model.params_and_cl_G(cl_NG, ab_fit + model.delta, var)

    if need_plots:
        make_plots(ID, theta, params_fid, cl_G_fid, cl_NG, kappa_lp, pixwin, outdir)
    del kappa_lp

    if need_coeffs:
        coeffs = taylor_coefficients(model.evaluate, params_fid, cl_G_fid, EPSILON, EPS_HESS)
        np.savez(
            output_path(outdir, ID),
            **coeffs,
            # calibration (Delta z = 0): (a, b) = weighted fit + calib_delta at every Delta z
            calib_delta           = model.delta,
            params_fit_fid        = params_fit_fid,
            calib_objective_fit   = f_fit,
            calib_objective_cal   = f_cal,
            N_cal                 = N_CAL,
            cal_seed              = CAL_SEED,
            n_cal_quantiles       = len(CAL_PROBS),
            # cosmology
            cosmo_params          = theta,
            cosmo_param_names     = np.array(COSMO_PARAM_NAMES),
            cosmo_params_raw      = model.sim.cosmo_params,
            cosmo_param_names_raw = np.array(COSMO_PARAM_NAMES_RAW),
            # metadata
            ID                    = ID,
            N_bins                = N_BINS,
            Nside                 = NSIDE,
            lmax                  = GEN_LMAX,
            ellmax_ccl            = ELLMAX,
            epsilon               = EPSILON,
            epsilon_hess          = EPS_HESS,
            N_fit                 = '3',
            fit_weights           = str(FIT_WEIGHTS),
            theory_model          = theory_model,
            pixel_window          = f'empirical effective window (pixelization + aliasing): {PW_PATH}',
            forward_model         = 'old: weighted G3 fit to fit_target(kappa_hr) (W_1024 healpy divided out) + calibration of the low-passed mocks against '
                                    'kappa_lp_pix; cl_NG up to 7*Nside/2-1 (constraint ell < 3*Nside), cl_G truncated to ell < 3*Nside',
        )


def main(ids, outdir, theory_model):
    os.makedirs(outdir, exist_ok=True)
    for name in PLOT_NAMES:
        os.makedirs(os.path.join(outdir, 'plots', name), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                        handlers=[logging.FileHandler(os.path.join(outdir, 'build.log')), logging.StreamHandler(sys.stdout)])
    logging.getLogger('healpy').setLevel(logging.WARNING)
    logging.info(f'Building training data for {len(ids)} sims -> {outdir}')
    logging.info(f'theory={theory_model}, gen_lmax={GEN_LMAX}, l_lp={L_LP}, fit_weights={FIT_WEIGHTS}, '
                 f'epsilon={EPSILON}, epsilon_hess={EPS_HESS}')

    nz         = load_nz(N_BINS)
    pixwin     = pixel_window(NSIDE, GEN_LMAX)                   # empirical effective W_ell (gptg.mocks.pixel_window)
    calibrator = Calibrator(pixwin, NSIDE, GEN_LMAX, L_LP)

    done, skipped, failed = 0, 0, []
    for ID in ids:
        if os.path.exists(output_path(outdir, ID)) and all(os.path.exists(f) for f in plot_paths(outdir, ID).values()):
            logging.info(f'[ID={ID:03d}] already exists, skipping')
            skipped += 1
            continue
        logging.info(f'[ID={ID:03d}] starting')
        t0 = time.time()
        try:
            process_one(ID, nz, pixwin, calibrator, outdir, theory_model)
            logging.info(f'[ID={ID:03d}] done in {time.time() - t0:.0f} s')
            done += 1
        except Exception as e:
            logging.error(f'[ID={ID:03d}] FAILED after {time.time() - t0:.0f} s: {e}')
            logging.error(traceback.format_exc())
            failed.append(ID)
    logging.info(f'Summary: {done} done, {skipped} skipped, {len(failed)} failed' + (f': {failed}' if failed else ''))


def stack_outputs(outdir, output_file=None):
    """Concatenate the per-ID files into one file (leading axis = ID), the format KaRMMa reads."""
    if output_file is None:
        output_file = os.path.join(outdir, os.path.basename(os.path.normpath(outdir)) + '.npz')
    ids = [ID for ID in range(1, N_COSMO + 1) if os.path.exists(output_path(outdir, ID))]
    if len(ids) != N_COSMO:
        print(f'Warning: only {len(ids)}/{N_COSMO} IDs available. Missing: {sorted(set(range(1, N_COSMO + 1)) - set(ids))}')
    keys = ['L_fid', 'sqrt_L_diag_fid', 'grad_L', 'grad_sqrt_L_diag',
            'hess_L_00', 'hess_L_11', 'hess_L_10', 'hess_sqrt_L_diag_00', 'hess_sqrt_L_diag_11', 'hess_sqrt_L_diag_10',
            'params_fid', 'grad_params', 'hess_params_00', 'hess_params_11', 'hess_params_10',
            'calib_delta', 'params_fit_fid', 'cosmo_params']
    stacked = {k: [] for k in keys}
    for ID in ids:
        with np.load(output_path(outdir, ID)) as f:
            for k in keys:
                stacked[k].append(f[k])
    out = {k: np.stack(v, axis=0) for k, v in stacked.items()}
    out['IDs'] = np.array(ids)
    out['cosmo_param_names'] = np.array(COSMO_PARAM_NAMES)
    np.savez(output_file, **out)
    print(f'Stacked {len(ids)} sims into {output_file}')
    for k, v in out.items():
        print(f'  {k}: shape {v.shape}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', nargs='?', default='build', choices=['build', 'stack'])
    parser.add_argument('--ids', type=int, nargs='+', default=None, help=f'sim IDs (default: 1..{N_COSMO})')
    parser.add_argument('--outdir', default=OUTPUT_DIR, help=f'output directory (default: {OUTPUT_DIR})')
    parser.add_argument('--theory', default=THEORY_MODEL, help=f'theory C_ell model (default: {THEORY_MODEL})')
    args = parser.parse_args()
    if args.mode == 'stack':
        stack_outputs(args.outdir)
    else:
        main(args.ids if args.ids is not None else list(range(1, N_COSMO + 1)), args.outdir, args.theory)
