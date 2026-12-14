"""
Theory C_ell of the convergence, auto and cross, for the tomographic bins.

A model is a choice of non-linear P(k), tracer and projection, together with the correction that was
measured for it against the Gower St sims. A correction belongs to its model: it is the sim / theory
ratio of that theory, so it is never applied to another one.

    'halofit_bias'  legacy: the theory of the older training sets, e.g. training_data_G3_old_weighted (same output
                    as fitter.derivatives.cl_ccl with bias):
                    CCL halofit; WeakLensingTracer, i.e. the shear ell factor, so C_ell is low by
                    (ell+2)(ell-1) / (ell(ell+1)) (33% at ell = 2, < 0.5% above ell = 20); Limber at all ell;
                    times bias.npy, the smoothed average over sims of C_sim / (C_theory W_ell^2), set to 1
                    below ell = 20. Only its auto entries b_ii are used: the cross spectra are rescaled by
                    sqrt(b_ii b_jj), which keeps the theory's correlation coefficient.
    'hmcode_kappa'  HMcode2020 (CAMB 'mead2020', A_s solved so that sigma8 is the sim's); convergence tracer;
                    exact (non-Limber) projection at ell <= L_LIMBER for the auto spectra, as Limber times the
                    ratio exact / Limber at Delta z = 0; cross spectra keep Limber's correlation coefficient
                    (see Theory). No correction.
    'hmcode_corrected'  the default (config.THEORY_MODEL; training_data_G3_hmcode_corrected, which passed the
                    coverage tests): 'hmcode_kappa' times the per-cosmology correction b(ell; theta) of cl_correction.ipynb
                    (saved by its step 8 to CORRECTION_PATH): b_ii smooth in ell, quadratic in the cosmology,
                    1 below ell = 20; cross spectra times sqrt(b_ii b_jj). The same b at every Delta z
                    (cl_correction.ipynb, step 7: it does not depend on Delta z).

theory_cl_vs_sims.ipynb compares 'halofit_bias' and 'hmcode_kappa' with the sims; cl_correction.ipynb
builds and checks the correction.
"""
from itertools import combinations_with_replacement

import numpy as np
import pyccl
from .config import BIAS_PATH, CORRECTION_PATH, THEORY_MODEL
from .nz import shift_nz_all
from .sims import ccl_cosmology

MODELS   = ('halofit_bias', 'hmcode_kappa', 'hmcode_corrected')
L_LIMBER = 100   # HMcode models: exact projection at ell <= L_LIMBER (as pyccl's l_limber: Limber only above it);
                 # exact / Limber at ell = 100 is 0.999.


def hmcode_cosmology(params):
    """pyccl Cosmology with CAMB's HMcode2020 P(k), normalized to the sim's sigma8."""
    Omega_m, sigma8, w, omega_b, h, n_s, m_nu = params
    Omega_b = omega_b / h / h
    base    = dict(Omega_c=Omega_m - Omega_b, Omega_b=Omega_b, h=h, n_s=n_s, w0=w, m_nu=m_nu,
                   transfer_function='boltzmann_camb')
    # CCL cannot rescale CAMB's non-linear P(k) to a sigma8, so solve for A_s: the linear P(k) is
    # proportional to A_s, so one linear run gives it exactly.
    A_s_guess = 2.1e-9
    A_s = A_s_guess * (sigma8 / pyccl.sigma8(pyccl.Cosmology(A_s=A_s_guess, matter_power_spectrum='linear', **base)))**2
    return pyccl.Cosmology(A_s=A_s, matter_power_spectrum='camb',
                           extra_parameters={'camb': {'halofit_version': 'mead2020'}}, **base)


def kappa_tracer(cosmo, n):
    """Convergence tracer of one bin: lensing kernel with the ell(ell+1) factor (der_angles=1)."""
    t = pyccl.Tracer()
    t.add_tracer(cosmo, kernel=pyccl.tracers.get_lensing_kernel(cosmo, dndz=(n[0], n[1])), der_bessel=-1, der_angles=1)
    return t


def correction(cosmo_params, path=CORRECTION_PATH):
    """
    b_ii(ell) of the 'hmcode_corrected' model, (n_bins, ellmax + 1) with the file's ellmax. Evaluated as in
    cl_correction.ipynb (and cl_correction_emulator.ClCorrection): theta = (Omega_m, S8, w, omega_b, h, n_s),
    standardized -> quadratic features -> amplitudes of the principal components -> log b at the band
    centres -> linear interpolation in log ell (constant beyond the first / last centre); b = 1 below l_min.
    """
    Omega_m, sigma8, w, omega_b, h, n_s = cosmo_params[:6]
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    theta = np.array([Omega_m, sigma8 * np.sqrt(Omega_m / 0.3), w, omega_b, h, n_s])
    z     = (theta - d['theta_mean']) / d['theta_std']
    feats = np.r_[1., z, [z[a] * z[b] for a, b in combinations_with_replacement(range(len(z)), 2)]]
    log_band = ((feats @ d['coef']) @ d['components']).reshape(d['mean'].shape) * d['sigma'] + d['mean']
    ell   = np.arange(int(d['ellmax']) + 1)
    hi    = ell >= int(d['l_min'])
    log_b = np.zeros((len(log_band), len(ell)))
    for i in range(len(log_band)):
        log_b[i, hi] = np.interp(np.log(ell[hi]), np.log(d['ell_centres']), log_band[i])
    return np.exp(log_b)


def apply_bias(cl, bias):
    """
    cl (n_bins, n_bins, n_ell) -> each auto spectrum times b_ii, each cross spectrum times sqrt(b_ii b_jj)
    (written as r_ij sqrt(C_ii b_ii C_jj b_jj), as in fitter.debiaser.ccl_biaser). ell where cl is 0 stay 0.
    """
    n_bins = cl.shape[0]
    r      = np.ones_like(cl)
    with np.errstate(invalid='ignore', divide='ignore'):
        for i in range(n_bins):
            for j in range(n_bins):
                if i != j:
                    r[i, j] = cl[i, j] / np.sqrt(cl[i, i] * cl[j, j])
        auto = np.array([cl[i, i] * bias[i, i] for i in range(n_bins)])
        out  = np.array([[r[i, j] * np.sqrt(auto[i] * auto[j]) for j in range(n_bins)] for i in range(n_bins)])
    nan = np.isnan(out)
    out[nan] = cl[nan]
    return out


class Theory:
    """
    Theory C_ell of one cosmology. The pyccl Cosmology (and its P(k)) is built once, so calls at
    several Delta z only redo the projection.

        th = Theory(cosmology_params(ID))           # model: config.THEORY_MODEL unless given (one of MODELS)
        cl = th(nz, ellmax, delta_z)      # (n_bins, n_bins, ellmax + 1)

    HMcode models, ell <= L_LIMBER:  C_ij(Delta z) = C^Limber_ij(Delta z) sqrt(R_i R_j),
                                      R_i = C^exact_ii / C^Limber_ii at Delta z = 0 (unshifted n(z), computed once).
    Why not the exact projection at every Delta z: CCL's exact projection (FKEM) has numerical noise that
    changes with Delta z, and the finite differences of the Taylor expansion (step 1e-3) amplify it
    (single_sim.ipynb, ID 44: C^G Taylor errors up to 5% at ell <= 100, vs < 0.4% with Limber).
    Why autos only: at ell = 2 the bins are almost fully correlated (smallest eigenvalue of the correlation
    matrix ~1e-4 exact, ~5e-4 Limber); a separate exact / Limber ratio for each cross spectrum made it
    negative at Delta z = 0.01 (Cholesky failed). sqrt(R_i R_j) is diag(sqrt R) C^Limber diag(sqrt R), which
    is positive definite whenever Limber is.
    Accuracy (IDs 44, 77, 107, 150): autos = exact at Delta z = 0 (R_i is 1.18-1.22 at ell = 2, 1.01-1.02 at
    ell = 10; a 2-sigma Delta z changes it by <= 1% at ell = 2, <= 0.03% at ell >= 20); crosses below exact
    by 2-7% at ell 2-9, <= 2% at 10-29, <= 0.6% at 30-100 (<= 0.1 of the cosmic variance of one C_ij).
    """
    def __init__(self, cosmo_params, model=THEORY_MODEL):
        if model not in MODELS:
            raise ValueError(f'model must be one of {MODELS}')
        self.model = model
        if model == 'halofit_bias':
            self.cosmo = ccl_cosmology(cosmo_params)
            self.bias  = np.load(BIAS_PATH)
        else:
            self.cosmo = hmcode_cosmology(cosmo_params)
        if model == 'hmcode_corrected':
            self.b = correction(cosmo_params)                  # (n_bins, ellmax_file + 1), b_ii
        self._exact = None                                     # (n(z) it was computed for, sqrt(R_i R_j) at ell 2..L_LIMBER)

    def _project(self, nz, ell, l_limber):
        """Convergence C_ell of every pair of bins at the ells `ell`: (n_bins, n_bins, len(ell))."""
        tracers = [kappa_tracer(self.cosmo, n) for n in nz]
        cl      = np.zeros((len(nz), len(nz), len(ell)))
        for i in range(len(nz)):
            for j in range(i + 1):
                cl[i, j] = cl[j, i] = pyccl.angular_cl(self.cosmo, tracers[i], tracers[j], ell, l_limber=l_limber,
                                                       limber_integration_method='spline')
        return cl

    def _exact_over_limber(self, nz):
        """sqrt(R_i R_j), R_i = exact / Limber auto C_ell, at ell = 2 .. L_LIMBER for this (unshifted) n(z); computed once."""
        same = (self._exact is not None and len(self._exact[0]) == len(nz)
                and all(np.array_equal(a, b) for a, b in zip(self._exact[0], nz)))
        if not same:
            ell = np.arange(2, L_LIMBER + 1)
            R   = np.einsum('iil->il', self._project(nz, ell, L_LIMBER)) / np.einsum('iil->il', self._project(nz, ell, -1))
            self._exact = ([np.array(n) for n in nz], np.sqrt(R[:, None] * R[None, :]))
        return self._exact[1]

    def __call__(self, nz, ellmax, delta_z=None):
        nz_dz  = nz if delta_z is None else shift_nz_all(nz, delta_z)
        n_bins = len(nz)
        cl     = np.zeros((n_bins, n_bins, ellmax + 1))
        ell    = np.arange(ellmax + 1)
        if self.model == 'halofit_bias':
            nz = nz_dz
            if self.bias.shape[-1] != ellmax + 1:
                raise ValueError(f'bias.npy has {self.bias.shape[-1]} ells, ellmax + 1 = {ellmax + 1}')
            for i in range(n_bins):
                for j in range(i + 1):
                    t_i = pyccl.WeakLensingTracer(self.cosmo, dndz=(nz[i][0], nz[i][1]))
                    t_j = pyccl.WeakLensingTracer(self.cosmo, dndz=(nz[j][0], nz[j][1]))
                    cl[i, j] = cl[j, i] = pyccl.angular_cl(self.cosmo, t_i, t_j, ell, limber_integration_method='spline')
            return apply_bias(cl, self.bias)
        cl[..., 2:] = self._project(nz_dz, ell[2:], -1)                 # Limber at every ell, at this Delta z
        n_ex = min(ellmax + 1, L_LIMBER + 1)
        cl[..., 2:n_ex] *= self._exact_over_limber(nz)[..., :n_ex - 2]  # exact autos up to L_LIMBER, ratio from Delta z = 0
        if self.model == 'hmcode_corrected':
            if len(self.b) != n_bins or ellmax >= self.b.shape[1]:
                raise ValueError(f'correction has {self.b.shape[0]} bins and ell up to {self.b.shape[1] - 1}; '
                                 f'asked for {n_bins} bins and ell up to {ellmax}')
            b  = self.b[:, :ellmax + 1]
            cl = cl * np.sqrt(b[:, None] * b[None, :])
        return cl
