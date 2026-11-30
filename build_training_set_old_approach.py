"""
Build the training set for the cosmology emulator with the OLD forward model
(fitter.derivatives.L_params_deltaz_second_order_taylor_cross, as in build_training_set.py),
with the same improvements as build_training_set_lowpass.py: compute and save the Cholesky
Taylor coefficients (L_fid, gradients, Hessians in Delta z) for every cosmology, plus
diagnostic plots.

Each (cosmology, Delta z) evaluation follows fitter.derivatives.compute_cl_G_and_params:
    - fit target: degrade_karmmalike(kappa_hr), i.e. kappa band-limited to 3*Nside-1 at Nside
    - cls: bias-corrected CCL cls up to 7*Nside/2-1, variance constraint from ell < 3*Nside
    - cl_G = C_NG_to_C_G(cls up to 7*Nside/2-1), truncated to ell < 3*Nside
with these changes:
    - G3 fit: phi(x)-weighted, variance-constrained least squares (cost / var, so BFGS converges)
    - calibration: the old forward model is y up to 3*Nside-1, G3(y), then pixel window and
      low-pass to 2*Nside (get_kappa_pixwin). At Delta z = 0 the (a, b) of each bin are tuned so
      that the PDF of those mocks matches kappa_lp_pix (low-pass to 2*Nside of ud_grade(kappa_hr)),
      the same target as in build_training_set_lowpass.py. The shift delta = (a, b)_cal - (a, b)_fit
      is added to the weighted fit at every Delta z (c always from the variance constraint).
so every ell axis has length 3*Nside, as in training_data_G3.npz. The density slabs of each
sim are loaded once and reused for all Delta z evaluations (only the lensing weights change).

Per ID this writes
    <OUTPUT_DIR>/cosmo_{ID:03d}.npz        -- Taylor coefficients
    <OUTPUT_DIR>/plots/PDF_lin/<ID>.png    -- kappa PDF (linear y), kappa_lp_pix vs mocks, with residuals
    <OUTPUT_DIR>/plots/PDF_log/<ID>.png    -- same, log y
    <OUTPUT_DIR>/plots/Cls/<ID>.png        -- auto/cross C_ell corner plot with mock/sim ratio panels
The mocks use the calibrated params_fid and cl_G_fid (Delta z = 0): y up to 3*Nside-1, G3(y),
then pixel window and low-pass to 2*Nside, i.e. the kappa the old KaRMMa forward model uses.
stack_outputs() concatenates all per-ID files into a single emulator-ready file, in the format
of training_data_G3.npz (cosmo_params = (Om, S8, w, ob, h, ns)).

Usage:
    python build_training_set_old_approach.py              # all IDs; safe to re-run, skips done
    python build_training_set_old_approach.py --ids 44 107 # a subset
    python build_training_set_old_approach.py stack        # after all IDs are done, stack into one file
"""

import os
import sys
import time
import argparse
import logging
import traceback
import warnings
import numpy as np
import healpy as hp
import torch
import pyccl
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.integrate import IntegrationWarning
from scipy.special import eval_legendre
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from fitter.GowerSt_map_maker import GowerStConvergenceIA_Deltaz
from fitter.delta_z_shifter import shift_nz_all
from fitter.derivatives import cl_ccl
from fitter.fitter import variance_from_Cl
from fitter.transform_cls import C_NG_to_C_G, invert_F_G3
from fitter.mocker import get_y_maps, get_kappa_pixwin
from fitter.transforms import degrade_karmmalike
from fitter.Gn import Gn

warnings.filterwarnings('ignore', category=IntegrationWarning)

# === Configuration ===
N_BINS      = 4
NSIDE       = 256
GEN_LMAX    = 3 * NSIDE - 1   # band limit of the Gaussian field (and of the fit target)
L_LP        = 2 * NSIDE       # low-pass applied to the mocks (pixel window included), and of kappa_lp_pix
EPSILON     = 1e-3        # gradient step; the fitted G3 params are noise-dominated below ~1e-5 (fit tolerance)
EPS_HESS    = 1e-2
N_FIT       = '3'         # G_N fit order, kept as string to match existing API
FIT_WEIGHTS = 'pdf'       # None (original unweighted fit) or 'pdf' (weight by phi(x))
assert N_FIT == '3', 'the calibration (g3_params, invert_F_G3) is written for G3'
N_COSMO     = 192

# calibration of (a, b) against low-passed mocks (Delta z = 0, once per ID)
N_CAL          = 3                                # fixed-seed mocks per objective evaluation
CAL_SEED       = 12345
CAL_PROBS      = np.linspace(0.001, 0.999, 999)   # quantiles compared
CAL_XATOL      = 1e-4
CAL_FATOL      = 1e-8
CAL_MAXFEV     = 200

# diagnostic plots
N_MOCKS        = 20
N_HIST         = 100
PCT_LO, PCT_HI = 0.1, 99.9   # clip the kappa range to these sim percentiles
PLOT_NAMES     = ['PDF_lin', 'PDF_log', 'Cls']

NZ_PATH    = '/spiff/ivanespinoza/KaRMMa_data/source_distributions/desy3/'
BIAS_PATH  = '/spiff/ivanespinoza/KaRMMa_data/photo_z_derivatives/bias.npy'
PW_PATH    = '/spiff/ivanespinoza/KaRMMa_data/pixel_window_functions/pixwin_Nside_256.npy'
COSMO_PATH = '/spiff/ssarnabo/GowerStSims/IvanData/GowerStCosmoPars.npy'
OUTPUT_DIR = '/spiff/ivanespinoza/KaRMMa_data/photo_z_derivatives/training_data_G3_old_weighted/'

ELLMAX = 7 * NSIDE // 2 - 1   # cl_ccl length, must match the bias array
NPIX   = hp.nside2npix(NSIDE)

COSMO_PARAM_NAMES_RAW = ['Omega_m', 'sigma_8', 'w', 'Omega_b_h2', 'h', 'n_s', 'm_nu']
COSMO_PARAM_NAMES     = ['Om', 'S8', 'w', 'ob', 'h', 'ns']   # as in training_data_G3.npz


def setup_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(output_dir, 'build.log')),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.getLogger('healpy').setLevel(logging.WARNING)   # healpy logs every map2alm/alm2map call at INFO


def load_inputs():
    bias = np.load(BIAS_PATH)
    nz = [np.load(os.path.join(NZ_PATH, f'source_bin{i+1}.npy'))
          for i in range(N_BINS)]
    cosmo_all = np.load(COSMO_PATH)
    pixwin = np.load(PW_PATH)
    return nz, bias, cosmo_all, pixwin


def output_path(output_dir, ID):
    return os.path.join(output_dir, f'cosmo_{ID:03d}.npz')


def plot_paths(output_dir, ID):
    return {name: os.path.join(output_dir, 'plots', name, f'{ID}.png') for name in PLOT_NAMES}


def theta_S8(cosmo_raw):
    theta = cosmo_raw[:6].copy()
    theta[1] *= np.sqrt(theta[0] / 0.3)   # sigma8 -> S8
    return theta


def fit_gn_with_constraint_weighted(x_data, y_data, N, cls, initial_params=None, weights=None):
    """
    Copy of fitter.fitter.fit_gn_with_constraint with optional per-point
    weights in the least-squares cost. weights='pdf' uses phi(x), i.e. the
    fraction of pixels in each (uniform-in-x) bin, so the fit is a per-pixel
    least squares instead of being dominated by the high-x tail.
    weights=None reproduces the original function.
    The cost is divided by var: the minimum is the same, but the cost is O(1), so BFGS
    converges (with the raw cost, O(1e-6), it stops after 0-4 iterations).
    """
    if weights is None:
        w = np.ones_like(x_data)
    elif isinstance(weights, str) and weights == 'pdf':
        w = norm.pdf(x_data)
    else:
        w = np.asarray(weights)
    w = w / w.mean()   # mean 1 keeps the cost on the same scale as the unweighted fit (BFGS tolerances)

    var = variance_from_Cl(cls)
    def calc_constrained_params(unconstrained_params, var, N):
        if N == '2':
            beta = unconstrained_params[0]
            alpha = np.sqrt(np.log(1 + var / beta**2))
            return np.array([alpha, beta])
        elif N == '3':
            a, b = unconstrained_params
            c = np.sqrt((np.exp(a**2) - 1 + 2*a*b + b**2) / var) - 1
            return np.array([a, b, c])
        else:
            raise ValueError(f"Cannot do a constrained fit for G{N}.")
    def cost_function(unconstrained_params):
        """Weighted least squares cost"""
        params = calc_constrained_params(unconstrained_params, var, N)
        try:
            y_pred = Gn(x_data, N, params)
            return np.sum(w * (y_pred - y_data)**2) / var
        except:
            return np.inf
    if initial_params is None:
        if N == '2':
            beta_grid = np.geomspace(1e-6, 1, 50)
            cost_grid = np.array([cost_function([b]) for b in beta_grid])
            beta_init = beta_grid[np.argmin(cost_grid)]
            initial_params = np.array([beta_init, np.nan])
        elif N == '3':
            a_grid = np.linspace(0.01, 1.7, 25)
            b_grid = np.linspace(0.01, 2.7, 25)
            cost_grid = np.array([
                [cost_function([aa, bb]) for aa in a_grid]
                for bb in b_grid
            ])
            j_min, i_min = np.unravel_index(np.argmin(cost_grid), cost_grid.shape)
            initial_params = np.array([a_grid[i_min], b_grid[j_min], np.nan])
        else:
            initial_params = np.ones(int(N))
    initial_unconstrained_params = initial_params[:int(N)-1]
    result = minimize(
        fun=cost_function,
        x0=initial_unconstrained_params,
        method='BFGS'
    )
    return calc_constrained_params(result.x, var, N)


def g3_params(u, var):
    """(a, b) -> (a, b, c), c from the variance constraint."""
    a, b = u
    return np.array([a, b, np.sqrt((np.exp(a**2) - 1 + 2*a*b + b**2) / var) - 1])


class FastHistogram:
    """
    fitter.auxiliary_functions.histogramer2d(map, 1000, (-10, 4.5)) with the map-independent
    parts cached: the Gaussianised ranks, their bins and counts only depend on the number of
    pixels. Returns the same (x_avg, y_avg).
    """
    def __init__(self, npix, n_bins=1000, x_range=(-10, 4.5)):
        cdf  = np.clip(np.arange(1, npix + 1) / npix, 1e-10, 1 - 1e-10)
        x    = norm.ppf(cdf)
        self.mask   = (x >= x_range[0]) & (x <= x_range[1])
        x_f         = x[self.mask]
        edges       = np.linspace(x_f.min(), x_f.max(), n_bins + 1)
        self.idx    = np.clip(np.digitize(x_f, edges) - 1, 0, n_bins - 1)
        self.n_bins = n_bins
        self.counts = np.bincount(self.idx, minlength=n_bins)
        self.keep   = self.counts > 0
        self.x_avg  = (0.5 * (edges[1:] + edges[:-1]))[self.keep]

    def __call__(self, m):
        y_sum = np.bincount(self.idx, weights=np.sort(m)[self.mask], minlength=self.n_bins)
        return self.x_avg, y_sum[self.keep] / self.counts[self.keep]


class Calibrator:
    """
    Tunes (a, b) of one bin so that the PDF of the old forward model's mocks (y up to GEN_LMAX,
    G3(y), pixel window and low-pass to L_LP) matches the sim map: squared difference of CAL_PROBS
    quantiles (divided by var), averaged over N_CAL mocks drawn from fixed white alms (same at
    every evaluation, so the objective is smooth), minimised with Nelder-Mead. Only the bin's
    auto cl_G is needed for its one-point PDF; it is computed as in C_NG_to_C_G (full cl,
    Gauss-Legendre with 3*ELLMAX nodes, truncated to GEN_LMAX).
    """
    def __init__(self, pixwin):
        self.ell        = np.arange(ELLMAX + 1)
        mu, self.wq     = np.polynomial.legendre.leggauss(3 * ELLMAX)
        self.P_ell      = np.array([eval_legendre(l, mu) for l in self.ell])
        self.ell_alm, _ = hp.Alm.getlm(GEN_LMAX)
        ell_pw, _       = hp.Alm.getlm(L_LP)
        self.pixwin_ell_filter = pixwin[ell_pw]
        state = np.random.get_state()
        np.random.seed(CAL_SEED)
        self.alm_white  = [hp.synalm(np.ones(GEN_LMAX + 1), lmax=GEN_LMAX) for _ in range(N_CAL)]
        np.random.set_state(state)

    def cl_G_auto(self, p, cl_ii):
        xi_NG = np.sum((2*self.ell + 1)[:, None] * self.P_ell * cl_ii[:, None], 0) / (4*np.pi)
        c     = 2*np.pi * np.sum(self.wq[None, :] * self.P_ell * invert_F_G3(xi_NG, p, p)[None, :], 1)
        c[:2] = 0
        return c[:GEN_LMAX + 1]

    def mock(self, p, cl_ii, a_white):
        sq    = np.sqrt(np.clip(self.cl_G_auto(p, cl_ii), 0, None))[self.ell_alm]
        kappa = Gn(hp.alm2map(a_white * sq, NSIDE, lmax=GEN_LMAX), N_FIT, p)
        return hp.alm2map(hp.map2alm(kappa, lmax=L_LP) * self.pixwin_ell_filter, NSIDE)   # as get_kappa_pixwin

    def objective(self, u, cl_ii, var, q_sim):
        p = g3_params(u, var)
        if not np.all(np.isfinite(p)) or p[0] <= 0 or p[1] < 0 or p[2] <= -1:
            return 1e10
        try:
            d = [np.mean((np.quantile(self.mock(p, cl_ii, a), CAL_PROBS) - q_sim)**2) / var for a in self.alm_white]
            return float(np.mean(d))
        except Exception:
            return 1e10

    def calibrate(self, kappa_map, cl_ii, var, u0):
        """Returns (a, b)_cal, objective at u0, objective at (a, b)_cal. cl_ii: full cl, var: from ell < 3*Nside."""
        q_sim = np.quantile(kappa_map, CAL_PROBS)
        f0    = self.objective(u0, cl_ii, var, q_sim)
        res   = minimize(self.objective, u0, args=(cl_ii, var, q_sim), method='Nelder-Mead',
                         options=dict(xatol=CAL_XATOL, fatol=CAL_FATOL, maxfev=CAL_MAXFEV))
        return res.x, f0, res.fun


class OldForwardModel:
    """
    G_N params and cl_G of the old forward model for one simulation,
    at any Delta z. The density slabs are loaded once.
    """
    def __init__(self, ID, nz, bias, pixwin):
        self.ID     = ID
        self.nz     = nz
        self.bias   = bias
        self.pixwin = pixwin
        self.sim    = GowerStConvergenceIA_Deltaz(ID, nz)   # loads the slabs, Delta z = 0
        self.hist   = FastHistogram(NPIX)
        self.delta  = np.zeros((N_BINS, 2))                 # calibration shift of (a, b), set by process_one

    def kappa_hr(self, Deltaz):
        # same lensing weights as GowerStConvergenceIA_Deltaz(ID, nz, Deltaz).get_kappa_map()
        if np.all(np.array(Deltaz) == 0):
            n_z = self.nz
        else:
            n_z = shift_nz_all(self.nz, Deltaz)
        kernels = [pyccl.WeakLensingTracer(self.sim.cosmo, dndz=(n_z[i][0], n_z[i][1])).get_kernel(self.sim.chi)[0]
                   for i in range(N_BINS)]
        W = np.array([self.sim.get_kernel_weight(k) for k in kernels])   # (N_BINS, N_slabs)
        return W @ self.sim.dens_arr   # = create_field for every bin, as one matrix product (~40x faster)

    def fit_stage(self, Deltaz, reference=False):
        """
        Returns (kappa_lp_pix or None, cl_NG (up to ELLMAX), (a, b) of the weighted fit, var) at Delta z,
        as fitter.derivatives.compute_cl_G_and_params but with the weighted fit.
        kappa_lp_pix (the calibration / plot reference) is only built if reference=True.
        """
        kappa_hr  = self.kappa_hr(Deltaz)
        kappa_fit = np.array([degrade_karmmalike(torch.tensor(kappa_hr[i])) for i in range(N_BINS)])
        kappa_lp_pix = None
        if reference:
            kappa_lr     = np.array([hp.ud_grade(kappa_hr[i], NSIDE) for i in range(N_BINS)])
            kappa_lp_pix = np.array([hp.alm2map(hp.map2alm(kappa_lr[i], L_LP), NSIDE) for i in range(N_BINS)])
        del kappa_hr

        cl_NG = cl_ccl(self.nz, self.ID, ELLMAX, Deltaz, self.bias)
        var   = np.array([variance_from_Cl(cl_NG[i, i, :GEN_LMAX+1]) for i in range(N_BINS)])
        u_fit = np.zeros((N_BINS, 2))
        for i in range(N_BINS):
            x, y     = self.hist(kappa_fit[i])
            u_fit[i] = fit_gn_with_constraint_weighted(x, y, N_FIT, cl_NG[i, i, :GEN_LMAX+1], weights=FIT_WEIGHTS)[:2]
        return kappa_lp_pix, cl_NG, u_fit, var

    def params_and_cl_G(self, cl_NG, u, var):
        params = np.array([g3_params(u[i], var[i]) for i in range(N_BINS)])
        return params, C_NG_to_C_G(cl_NG, params, N_BINS, N_FIT)[:, :, :GEN_LMAX+1]

    def evaluate(self, Deltaz=None):
        """Returns (params, cl_G, None) at Delta z, with (a, b) = weighted fit + self.delta."""
        if Deltaz is None:
            Deltaz = np.zeros(N_BINS)
        _, cl_NG, u_fit, var = self.fit_stage(Deltaz)
        params, cl_G = self.params_and_cl_G(cl_NG, u_fit + self.delta, var)
        return params, cl_G, None


def cholesky_L(cl_G):
    return np.linalg.cholesky(cl_G.T).T


def taylor_coefficients(model, params_fid, cl_G_fid):
    """
    Same Taylor coefficients as fitter.derivatives.L_params_deltaz_second_order_taylor_cross:
    gradient in all Delta z directions (step EPSILON), Hessian h00, h11, h10 (step EPS_HESS).
    """
    diag_idx  = np.arange(N_BINS)
    sqrt_diag = lambda L: np.sqrt(L[diag_idx, diag_idx])
    L_fid     = cholesky_L(cl_G_fid)

    def at(Dz):
        params, cl_G, _ = model.evaluate(Dz)
        return params, cholesky_L(cl_G)

    # Gradient: central differences in each Delta z_k
    n_ell = L_fid.shape[-1]
    params_m = np.zeros((N_BINS, N_BINS, int(N_FIT))); params_p = np.zeros_like(params_m)
    L_m = np.zeros((N_BINS, N_BINS, N_BINS, n_ell));   L_p = np.zeros_like(L_m)
    for k in range(N_BINS):
        Dz = np.zeros(N_BINS); Dz[k] = -EPSILON
        params_m[k], L_m[k] = at(Dz)
        Dz = np.zeros(N_BINS); Dz[k] = EPSILON
        params_p[k], L_p[k] = at(Dz)
    out = dict(
        L_fid            = L_fid,
        sqrt_L_diag_fid  = sqrt_diag(L_fid),
        grad_L           = 0.5 * (L_p - L_m) / EPSILON,
        grad_sqrt_L_diag = 0.5 * (np.sqrt(L_p[:, diag_idx, diag_idx]) - np.sqrt(L_m[:, diag_idx, diag_idx])) / EPSILON,
        params_fid       = params_fid,
        grad_params      = 0.5 * (params_p - params_m) / EPSILON,
    )

    def at2(dz0, dz1):
        Dz = np.zeros(N_BINS); Dz[0] = dz0; Dz[1] = dz1
        return at(Dz)

    eh = EPS_HESS
    # Hessians h00 (Delta z_1) and h11 (Delta z_2)
    for name, (sp, sm) in {'00': ((eh, 0), (-eh, 0)), '11': ((0, eh), (0, -eh))}.items():
        par_p, L_pp = at2(*sp)
        par_m, L_mm = at2(*sm)
        out[f'hess_L_{name}']           = (L_pp + L_mm - 2 * L_fid) / eh**2
        out[f'hess_sqrt_L_diag_{name}'] = (sqrt_diag(L_pp) + sqrt_diag(L_mm) - 2 * sqrt_diag(L_fid)) / eh**2
        out[f'hess_params_{name}']      = (par_p + par_m - 2 * params_fid) / eh**2

    # Hessian h10: Delta z_1 and Delta z_2 jointly
    par_pp, L_pp = at2( eh,  eh)
    par_pm, L_pm = at2( eh, -eh)
    par_mp, L_mp = at2(-eh,  eh)
    par_mm, L_mm = at2(-eh, -eh)
    out['hess_L_10']           = (L_pp - L_pm - L_mp + L_mm) / (4 * eh**2)
    out['hess_sqrt_L_diag_10'] = (sqrt_diag(L_pp) - sqrt_diag(L_pm) - sqrt_diag(L_mp) + sqrt_diag(L_mm)) / (4 * eh**2)
    out['hess_params_10']      = (par_pp - par_pm - par_mp + par_mm) / (4 * eh**2)
    return out


# === Diagnostic plots ===
def get_pdf(m, edges):
    # normalise by total Npix (not in-range counts) so mocks/sim share the same normalisation
    return np.histogram(m, bins=edges)[0] / (NPIX * np.diff(edges))

def get_cls(maps):
    # all auto + cross spectra, (N_BINS, N_BINS, L_LP+1)
    alms = [hp.map2alm(m, lmax=L_LP, use_pixel_weights=True) for m in maps]
    cls  = np.zeros((N_BINS, N_BINS, L_LP + 1))
    for i in range(N_BINS):
        for j in range(i + 1):
            cls[i, j] = cls[j, i] = hp.alm2cl(alms[i], alms[j])
    return cls

def plot_pdf(kappa_lp_pix, k_mocks, logscale, title, fname):
    # sim vs mocks per bin, with a residual panel under each:
    # linear y -> (mock - sim) / max(sim);  log y -> (mock - sim) / sim, to see the tails
    fig  = plt.figure(figsize=(11, 9))
    gs   = fig.add_gridspec(5, 2, height_ratios=[3, 1, 0.6, 3, 1], hspace=0.08, wspace=0.25)
    for i in range(N_BINS):
        r, c   = 3*(i // 2), i % 2
        ax     = fig.add_subplot(gs[r, c])
        ax_res = fig.add_subplot(gs[r+1, c], sharex=ax)

        k_lo, k_hi = np.percentile(kappa_lp_pix[i], [PCT_LO, PCT_HI])
        edges   = np.linspace(k_lo, k_hi, N_HIST + 1)
        centers = 0.5 * (edges[1:] + edges[:-1])

        pdf_sim    = get_pdf(kappa_lp_pix[i], edges)
        pdf_mocks  = np.array([get_pdf(k_mocks[n, i], edges) for n in range(len(k_mocks))])
        pdf_mean, pdf_std = pdf_mocks.mean(0), pdf_mocks.std(0)

        l_sim, = ax.plot(centers, pdf_sim, 'k-')
        l_emu, = ax.plot(centers, pdf_mean, 'C3--')
        f_emu  = ax.fill_between(centers, pdf_mean - pdf_std, pdf_mean + pdf_std, color='C3', alpha=0.3)

        if logscale:
            ax.set_yscale('log')
            norm_ = np.where(pdf_sim > 0, pdf_sim, np.nan)
            ax_res.set_ylabel(r'$\Delta P / P$')
            ax_res.set_ylim(-0.3, 0.3)
        else:
            norm_ = pdf_sim.max()
            ax_res.set_ylabel(r'$\Delta P / P_{\rm max}$')
            ax_res.set_ylim(-0.08, 0.08)
        ax_res.plot(centers, (pdf_mean - pdf_sim) / norm_, 'C3-')
        ax_res.fill_between(centers, (pdf_mean - pdf_std - pdf_sim) / norm_, (pdf_mean + pdf_std - pdf_sim) / norm_,
                            color='C3', alpha=0.3)
        ax_res.axhline(0, color='k', lw=0.8)

        ax.set_xlim(k_lo, k_hi)
        ax.set_title(f'bin {i+1}')
        ax.set_ylabel(r'$P(\kappa)$')
        ax_res.set_xlabel(r'$\kappa$')
        ax_res.ticklabel_format(axis='x', style='sci', scilimits=(0, 0), useMathText=True)
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.xaxis.get_offset_text().set_visible(False)

    fig.legend([l_sim, (l_emu, f_emu)],
               ['Gower St sim', f'KaRMMa mocks, calibrated fit, low-passed to $\\ell \\leq 2N_{{\\rm side}}$ (mean $\\pm 1\\sigma$ of {len(k_mocks)})'],
               loc='lower center', ncol=3, fontsize=9, frameon=False)
    fig.suptitle(title)
    fig.subplots_adjust(bottom=0.09, top=0.93)
    fig.savefig(fname, dpi=150)
    plt.close(fig)

def plot_cls(kappa_lp_pix, k_mocks, title, fname):
    cl_sim   = get_cls(kappa_lp_pix)
    cl_mocks = np.array([get_cls(k_mocks[n]) for n in range(len(k_mocks))])
    cl_mean, cl_std = cl_mocks.mean(0), cl_mocks.std(0)

    ells = np.arange(L_LP + 1)
    sel  = ells >= 2
    fig  = plt.figure(figsize=(14, 16))
    outer = fig.add_gridspec(N_BINS, N_BINS, hspace=0.3, wspace=0.3, top=0.94, bottom=0.05)
    for i in range(N_BINS):
        for j in range(i + 1):
            inner = outer[i, j].subgridspec(2, 1, height_ratios=[3, 1], hspace=0)
            ax    = fig.add_subplot(inner[0])
            ax_r  = fig.add_subplot(inner[1], sharex=ax)

            l_sim, = ax.loglog(ells[sel], cl_sim[i, j, sel], 'k-')
            l_emu, = ax.loglog(ells[sel], cl_mean[i, j, sel], 'C3--')
            f_emu  = ax.fill_between(ells[sel], (cl_mean - cl_std)[i, j, sel], (cl_mean + cl_std)[i, j, sel],
                                     color='C3', alpha=0.3)
            ax.set_title(f'({i+1},{j+1})', fontsize=10)
            ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel(r'$C_\ell$')

            # ratio mocks / sim, band = mock scatter / sim
            ratio     = cl_mean[i, j, sel] / cl_sim[i, j, sel]
            ratio_err = cl_std[i, j, sel] / cl_sim[i, j, sel]
            ax_r.axhline(1, color='k', lw=0.8)
            ax_r.plot(ells[sel], ratio, 'C3-')
            ax_r.fill_between(ells[sel], ratio - ratio_err, ratio + ratio_err, color='C3', alpha=0.3)
            ax_r.set_xscale('log')
            ax_r.set_ylim(0.2, 1.8)
            if i == N_BINS - 1:
                ax_r.set_xlabel(r'$\ell$')
            if j == 0:
                ax_r.set_ylabel('mock / sim')

    ax_leg = fig.add_subplot(outer[0, 1:])
    ax_leg.axis('off')
    ax_leg.legend([l_sim, (l_emu, f_emu)],
                  ['Gower St sim', f'KaRMMa mocks, calibrated fit (mean $\\pm 1\\sigma$ of {len(k_mocks)})'],
                  loc='center', fontsize=12, frameon=False)
    fig.suptitle(title, y=0.975)
    fig.savefig(fname, dpi=150)
    plt.close(fig)

def lowpass_map(m, lmax):
    return hp.alm2map(hp.map2alm(m, lmax=lmax, use_pixel_weights=True), hp.npix2nside(len(m)), lmax=lmax)

def make_plots(ID, theta, params_fid, cl_G_fid, kappa_lp_pix, pixwin, output_dir):
    # mocks as the old forward model sees them: y up to GEN_LMAX, G3(y), then pixel window and low-pass to L_LP
    ell_pixwin, _     = hp.Alm.getlm(L_LP)
    pixwin_ell_filter = pixwin[ell_pixwin]
    np.random.seed(ID)
    k_mocks = []
    for _ in range(N_MOCKS):
        y_maps, _ = get_y_maps(cl_G_fid, NSIDE, N_BINS, GEN_LMAX)
        k_mocks.append(get_kappa_pixwin(y_maps, N_BINS, N_FIT, params_fid, NSIDE, pixwin_ell_filter))
    k_mocks = np.array(k_mocks)

    title = (f'ID {ID}:  $\\Omega_m$={theta[0]:.3f}, $S_8$={theta[1]:.3f}, '
             f'$w$={theta[2]:.3f}, $\\omega_b$={theta[3]:.4f}, $h$={theta[4]:.3f}, $n_s$={theta[5]:.3f}')
    fname = plot_paths(output_dir, ID)
    plot_pdf(kappa_lp_pix, k_mocks, False, title, fname['PDF_lin'])
    plot_pdf(kappa_lp_pix, k_mocks, True,  title, fname['PDF_log'])
    plot_cls(kappa_lp_pix, k_mocks, title, fname['Cls'])


def process_one(ID, nz, bias, cosmo_all, pixwin, calibrator, output_dir):
    """Taylor coefficients and diagnostic plots for one cosmology (only what is missing)."""
    need_coeffs = not os.path.exists(output_path(output_dir, ID))
    need_plots  = not all(os.path.exists(f) for f in plot_paths(output_dir, ID).values())
    cosmo_raw   = cosmo_all[ID - 1]   # 1-indexed ID -> 0-indexed row
    theta       = theta_S8(cosmo_raw)

    model = OldForwardModel(ID, nz, bias, pixwin)
    kappa_lp_pix, cl_NG, u_fit, var = model.fit_stage(np.zeros(N_BINS), reference=True)

    # calibration shift of (a, b) at Delta z = 0 (reused from the saved file if only the plots are missing)
    obj_fit = obj_cal = np.full(N_BINS, np.nan)
    if need_coeffs:
        obj_fit, obj_cal = np.zeros(N_BINS), np.zeros(N_BINS)
        for i in range(N_BINS):
            t0 = time.time()
            u_cal, obj_fit[i], obj_cal[i] = calibrator.calibrate(kappa_lp_pix[i], cl_NG[i, i], var[i], u_fit[i])
            model.delta[i] = u_cal - u_fit[i]
            logging.info(f"[ID={ID:03d}] bin {i+1}: (a, b) = ({u_fit[i][0]:.4f}, {u_fit[i][1]:.4f}) -> "
                         f"({u_cal[0]:.4f}, {u_cal[1]:.4f}), objective {obj_fit[i]:.2e} -> {obj_cal[i]:.2e} ({time.time()-t0:.0f} s)")
    else:
        with np.load(output_path(output_dir, ID)) as f:
            model.delta = f['calib_delta']
    params_fit_fid = np.array([g3_params(u_fit[i], var[i]) for i in range(N_BINS)])
    params_fid, cl_G_fid = model.params_and_cl_G(cl_NG, u_fit + model.delta, var)

    if need_plots:
        make_plots(ID, theta, params_fid, cl_G_fid, kappa_lp_pix, pixwin, output_dir)
    del kappa_lp_pix

    if need_coeffs:
        coeffs = taylor_coefficients(model, params_fid, cl_G_fid)
        np.savez(
            output_path(output_dir, ID),
            **coeffs,
            # Cosmology
            # Calibration (Delta z = 0): (a, b) = weighted fit + calib_delta at every Delta z
            calib_delta           = model.delta,
            params_fit_fid        = params_fit_fid,
            calib_objective_fit   = obj_fit,
            calib_objective_cal   = obj_cal,
            N_cal                 = N_CAL,
            cal_seed              = CAL_SEED,
            n_cal_quantiles       = len(CAL_PROBS),
            # Cosmology
            cosmo_params          = theta,
            cosmo_param_names     = np.array(COSMO_PARAM_NAMES),
            cosmo_params_raw      = cosmo_raw,
            cosmo_param_names_raw = np.array(COSMO_PARAM_NAMES_RAW),
            # Metadata
            ID                    = ID,
            N_bins                = N_BINS,
            Nside                 = NSIDE,
            lmax                  = GEN_LMAX,
            ellmax_ccl            = ELLMAX,
            epsilon               = EPSILON,
            epsilon_hess          = EPS_HESS,
            N_fit                 = N_FIT,
            fit_weights           = str(FIT_WEIGHTS),
            forward_model         = 'old: weighted G3 fit to degrade_karmmalike(kappa_hr) + calibration of get_kappa_pixwin mocks against kappa_lp_pix; cl_NG up to 7*Nside/2-1 (constraint ell < 3*Nside), cl_G truncated to ell < 3*Nside',
        )


def main(ids, output_dir):
    setup_logging(output_dir)
    for name in PLOT_NAMES:
        os.makedirs(os.path.join(output_dir, 'plots', name), exist_ok=True)
    logging.info("=" * 60)
    logging.info(f"Building old-approach training set (weighted + calibrated G3): {len(ids)} cosmologies")
    logging.info(f"Output dir: {output_dir}")
    logging.info(f"gen_lmax={GEN_LMAX}, N_fit={N_FIT}, fit_weights={FIT_WEIGHTS}, epsilon={EPSILON}, epsilon_hess={EPS_HESS}")
    logging.info("=" * 60)

    nz, bias, cosmo_all, pixwin = load_inputs()
    calibrator = Calibrator(pixwin)

    n_done = 0
    n_skipped = 0
    n_failed = 0
    failed_ids = []

    for ID in ids:
        done_coeffs = os.path.exists(output_path(output_dir, ID))
        done_plots  = all(os.path.exists(f) for f in plot_paths(output_dir, ID).values())
        if done_coeffs and done_plots:
            logging.info(f"[ID={ID:03d}] already exists, skipping")
            n_skipped += 1
            continue

        logging.info(f"[ID={ID:03d}] starting" + (" (plots only)" if done_coeffs else ""))
        t0 = time.time()
        try:
            process_one(ID, nz, bias, cosmo_all, pixwin, calibrator, output_dir)
            dt = time.time() - t0
            logging.info(f"[ID={ID:03d}] done in {dt:.1f}s")
            n_done += 1
        except Exception as e:
            dt = time.time() - t0
            logging.error(f"[ID={ID:03d}] FAILED after {dt:.1f}s: {e}")
            logging.error(traceback.format_exc())
            n_failed += 1
            failed_ids.append(ID)
        sys.stdout.flush()

    logging.info("=" * 60)
    logging.info(f"Summary: {n_done} done, {n_skipped} skipped, {n_failed} failed")
    if failed_ids:
        logging.info(f"Failed IDs: {failed_ids}")
    logging.info("=" * 60)


def stack_outputs(output_dir, output_file=None):
    """
    After main() succeeds, concatenate per-ID files into a single emulator-ready
    file (same keys and layout as training_data_G3.npz), stacked along a new
    leading axis over the available IDs.
    """
    if output_file is None:
        output_file = os.path.join(output_dir, 'training_data_G3_old_weighted.npz')

    ids = [ID for ID in range(1, N_COSMO + 1) if os.path.exists(output_path(output_dir, ID))]
    if len(ids) != N_COSMO:
        missing = sorted(set(range(1, N_COSMO + 1)) - set(ids))
        print(f"Warning: only {len(ids)}/{N_COSMO} IDs available. Missing: {missing}")

    array_keys = [
        'L_fid', 'sqrt_L_diag_fid',
        'grad_L', 'grad_sqrt_L_diag',
        'hess_L_00', 'hess_L_11', 'hess_L_10',
        'hess_sqrt_L_diag_00', 'hess_sqrt_L_diag_11', 'hess_sqrt_L_diag_10',
        'params_fid', 'grad_params',
        'hess_params_00', 'hess_params_11', 'hess_params_10',
        'calib_delta', 'params_fit_fid',
        'cosmo_params',
    ]

    stacked = {k: [] for k in array_keys}
    for ID in ids:
        with np.load(output_path(output_dir, ID)) as f:
            for k in array_keys:
                stacked[k].append(f[k])

    out = {k: np.stack(v, axis=0) for k, v in stacked.items()}
    out['IDs'] = np.array(ids)
    out['cosmo_param_names'] = np.array(COSMO_PARAM_NAMES)

    np.savez(output_file, **out)
    print(f"Stacked {len(ids)} cosmologies into {output_file}")
    for k, v in out.items():
        print(f"  {k}: shape {v.shape}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', nargs='?', default='build', choices=['build', 'stack'])
    parser.add_argument('--ids', type=int, nargs='+', default=None,
                        help=f'simulation IDs to process (default: 1..{N_COSMO})')
    parser.add_argument('--outdir', default=OUTPUT_DIR, help=f'output directory (default: {OUTPUT_DIR})')
    args = parser.parse_args()

    if args.mode == 'stack':
        stack_outputs(args.outdir)
    else:
        main(args.ids if args.ids is not None else list(range(1, N_COSMO + 1)), args.outdir)
