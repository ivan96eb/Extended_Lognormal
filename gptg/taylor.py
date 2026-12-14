"""
Second-order Taylor expansion in the photo-z shifts Delta z, by finite differences.

For a function Delta z -> (params, cl_G) (the G3 params and Gaussian C_ell of one sim), KaRMMa needs
around Delta z = 0:
  - params: gradient in every Delta z_k, and the Hessian terms 00, 11 and 10 (bins 1 and 2 have the
    widest priors; the others enter linearly);
  - cl_G through its upper Cholesky factor L (cl_G = L^T L, positive definite for any Delta z):
    off-diagonal L expanded directly, diagonal L_ii through sqrt(L_ii) (so L_ii >= 0 after squaring).

Gradients use central differences with step eps, Hessians with step eps_hess:
    h_kk = (f(+e_k) + f(-e_k) - 2 f(0)) / eps_hess^2,
    h_10 = (f(+,+) - f(+,-) - f(-,+) + f(-,-)) / (4 eps_hess^2).
The fitted G3 params are noise-dominated for steps below ~1e-5 (fit tolerance), hence eps = 1e-3.

Same output (keys and values) as taylor_coefficients in build_training_set_old_approach.py (removed in ecdfe0a).
"""
import numpy as np


def cholesky_L(cl_G):
    """Upper Cholesky factor per ell: cl_G[:, :, ell] = L[:, :, ell]^T L[:, :, ell]."""
    return np.linalg.cholesky(cl_G.T).T


def taylor_coefficients(evaluate, params_fid, cl_G_fid, eps=1e-3, eps_hess=1e-2):
    """
    evaluate(delta_z) -> (params (n_bins, 3), cl_G (n_bins, n_bins, n_ell)); params_fid, cl_G_fid at delta_z = 0.
    Returns a dict of the expansion coefficients (L_fid, grad_L, hess_L_00, ..., grad_params, ...).
    """
    n_bins    = len(params_fid)
    diag      = np.arange(n_bins)
    sqrt_diag = lambda L: np.sqrt(L[diag, diag])
    L_fid     = cholesky_L(cl_G_fid)

    def at(dz):
        params, cl_G = evaluate(dz)
        return params, cholesky_L(cl_G)

    # gradient: central differences in each Delta z_k
    n_ell    = L_fid.shape[-1]
    params_m = np.zeros((n_bins, n_bins, params_fid.shape[1])); params_p = np.zeros_like(params_m)
    L_m      = np.zeros((n_bins, n_bins, n_bins, n_ell));       L_p      = np.zeros_like(L_m)
    for k in range(n_bins):
        dz = np.zeros(n_bins); dz[k] = -eps
        params_m[k], L_m[k] = at(dz)
        dz = np.zeros(n_bins); dz[k] = eps
        params_p[k], L_p[k] = at(dz)
    out = dict(
        L_fid            = L_fid,
        sqrt_L_diag_fid  = sqrt_diag(L_fid),
        grad_L           = 0.5 * (L_p - L_m) / eps,
        grad_sqrt_L_diag = 0.5 * (np.sqrt(L_p[:, diag, diag]) - np.sqrt(L_m[:, diag, diag])) / eps,
        params_fid       = params_fid,
        grad_params      = 0.5 * (params_p - params_m) / eps,
    )

    def at2(dz0, dz1):
        dz = np.zeros(n_bins); dz[0] = dz0; dz[1] = dz1
        return at(dz)

    eh = eps_hess
    # Hessian h00 (Delta z_1) and h11 (Delta z_2)
    for name, (sp, sm) in {'00': ((eh, 0), (-eh, 0)), '11': ((0, eh), (0, -eh))}.items():
        par_p, L_pp = at2(*sp)
        par_m, L_mm = at2(*sm)
        out[f'hess_L_{name}']           = (L_pp + L_mm - 2 * L_fid) / eh**2
        out[f'hess_sqrt_L_diag_{name}'] = (sqrt_diag(L_pp) + sqrt_diag(L_mm) - 2 * sqrt_diag(L_fid)) / eh**2
        out[f'hess_params_{name}']      = (par_p + par_m - 2 * params_fid) / eh**2

    # Hessian h10: Delta z_1 and Delta z_2 together
    par_pp, L_pp = at2( eh,  eh)
    par_pm, L_pm = at2( eh, -eh)
    par_mp, L_mp = at2(-eh,  eh)
    par_mm, L_mm = at2(-eh, -eh)
    out['hess_L_10']           = (L_pp - L_pm - L_mp + L_mm) / (4 * eh**2)
    out['hess_sqrt_L_diag_10'] = (sqrt_diag(L_pp) - sqrt_diag(L_pm) - sqrt_diag(L_mp) + sqrt_diag(L_mm)) / (4 * eh**2)
    out['hess_params_10']      = (par_pp - par_pm - par_mp + par_mm) / (4 * eh**2)
    return out


def taylor_predict(coeffs, delta_z):
    """
    (params, cl_G) at delta_z from the coefficients of taylor_coefficients: what KaRMMa does with the
    training data (same expansion as fitter.derivatives.L_params_deltaz_second_order_taylor_cross).
    """
    dz   = np.asarray(delta_z, dtype=float)
    diag = np.arange(len(dz))
    quad = lambda name: 0.5 * dz[0]**2 * coeffs[f'{name}_00'] + 0.5 * dz[1]**2 * coeffs[f'{name}_11'] \
                        + dz[0] * dz[1] * coeffs[f'{name}_10']
    L = coeffs['L_fid'] + np.einsum('kijl,k->ijl', coeffs['grad_L'], dz) + quad('hess_L')
    sqrt_diag = coeffs['sqrt_L_diag_fid'] + np.einsum('kil,k->il', coeffs['grad_sqrt_L_diag'], dz) + quad('hess_sqrt_L_diag')
    L[diag, diag] = sqrt_diag**2
    params = coeffs['params_fid'] + np.einsum('kjl,k->jl', coeffs['grad_params'], dz) + quad('hess_params')
    return params, np.einsum('kil,kjl->ijl', L, L)
