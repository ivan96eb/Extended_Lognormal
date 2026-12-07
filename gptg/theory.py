"""
Theory C_ell of the convergence, auto and cross, for the tomographic bins.

A model is a choice of non-linear P(k), tracer and projection, together with the correction that was
measured for it against the Gower St sims. A correction belongs to its model: it is the sim / theory
ratio of that theory, so it is never applied to another one.

    'halofit_bias'  what the current training data uses (same output as fitter.derivatives.cl_ccl with bias):
                    CCL halofit; WeakLensingTracer, i.e. the shear ell factor, so C_ell is low by
                    (ell+2)(ell-1) / (ell(ell+1)) (33% at ell = 2, < 0.5% above ell = 20); Limber at all ell;
                    times bias.npy, the smoothed average over sims of C_sim / (C_theory W_ell^2), set to 1
                    below ell = 20. Only its auto entries b_ii are used: the cross spectra are rescaled by
                    sqrt(b_ii b_jj), which keeps the theory's correlation coefficient.
    'hmcode_kappa'  HMcode2020 (CAMB 'mead2020', A_s solved so that sigma8 is the sim's); convergence tracer;
                    exact (non-Limber) projection below ell = L_LIMBER. No correction yet: the
                    per-cosmology correction for this model is still to be built.

theory_cl_vs_sims.ipynb compares both with the sims.
"""
import numpy as np
import pyccl
from .config import BIAS_PATH
from .nz import shift_nz_all
from .sims import ccl_cosmology

MODELS   = ('halofit_bias', 'hmcode_kappa')
L_LIMBER = 100   # 'hmcode_kappa': exact projection below this ell. Fixed, not 'auto': an ell-switch that
                 # moves between finite-difference evaluations would put jumps in the Delta z derivatives.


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

        th = Theory(cosmology_params(ID), model='halofit_bias')
        cl = th(nz, ellmax, delta_z)      # (n_bins, n_bins, ellmax + 1)
    """
    def __init__(self, cosmo_params, model='halofit_bias'):
        if model not in MODELS:
            raise ValueError(f'model must be one of {MODELS}')
        self.model = model
        if model == 'halofit_bias':
            self.cosmo = ccl_cosmology(cosmo_params)
            self.bias  = np.load(BIAS_PATH)
        else:
            self.cosmo = hmcode_cosmology(cosmo_params)

    def __call__(self, nz, ellmax, delta_z=None):
        nz     = nz if delta_z is None else shift_nz_all(nz, delta_z)
        n_bins = len(nz)
        cl     = np.zeros((n_bins, n_bins, ellmax + 1))
        ell    = np.arange(ellmax + 1)
        if self.model == 'halofit_bias':
            if self.bias.shape[-1] != ellmax + 1:
                raise ValueError(f'bias.npy has {self.bias.shape[-1]} ells, ellmax + 1 = {ellmax + 1}')
            for i in range(n_bins):
                for j in range(i + 1):
                    t_i = pyccl.WeakLensingTracer(self.cosmo, dndz=(nz[i][0], nz[i][1]))
                    t_j = pyccl.WeakLensingTracer(self.cosmo, dndz=(nz[j][0], nz[j][1]))
                    cl[i, j] = cl[j, i] = pyccl.angular_cl(self.cosmo, t_i, t_j, ell, limber_integration_method='spline')
            return apply_bias(cl, self.bias)
        tracers = [kappa_tracer(self.cosmo, n) for n in nz]
        for i in range(n_bins):
            for j in range(i + 1):
                cl[i, j, 2:] = cl[j, i, 2:] = pyccl.angular_cl(self.cosmo, tracers[i], tracers[j], ell[2:], l_limber=L_LIMBER,
                                                               limber_integration_method='spline')
        return cl
