"""
C_ell of kappa (non-Gaussian) -> C_ell of the Gaussian field y, for kappa_i = G3(y_i | p_i).

Each pair of bins (i, j) goes through the correlation function:

    C_NG(ell) --Legendre--> xi_NG(theta) --invert F--> xi_G(theta) --Legendre--> C_G(ell)

where, for unit-variance y_i, y_j with correlation xi_G, the correlation of the G3 fields is (closed form)

    xi_NG = F(xi_G) = A (exp(a_i a_j xi_G) - 1) + B xi_G,
    A = beta_i beta_j,   B = gamma_i gamma_j + a_j beta_j gamma_i + a_i beta_i gamma_j,
    beta = 1 / (1 + c),  gamma = b / (1 + c).

For a_i a_j > 0 and B >= 0 (all G3 fits of the Gower St sims: a, b, c > 0), F is increasing and convex,
so xi_G = F^-1(xi_NG) is unique and Newton's method started at xi_G = 1 converges.

The Legendre transforms use Gauss-Legendre quadrature with 3 * lmax nodes (lmax = last ell of the input).

Contents
    cl_to_xi, xi_to_cl   the two Legendre transforms
    F_G3, invert_F_G3    xi_NG(xi_G) and its inverse for a pair of G3 transforms
    cl_NG_to_cl_G        all pairs; same output as fitter.transform_cls.C_NG_to_C_G(..., N='3')
"""
from functools import lru_cache
import numpy as np
from scipy.special import eval_legendre

QUAD_ORDER = 3   # number of quadrature nodes = QUAD_ORDER * lmax


@lru_cache(maxsize=4)
def _quadrature(lmax):
    """Gauss-Legendre nodes mu and weights w, Legendre polynomials P[ell, node], (2 ell + 1) P."""
    mu, w = np.polynomial.legendre.leggauss(QUAD_ORDER * lmax)
    ell   = np.arange(lmax + 1)
    P     = np.array([eval_legendre(l, mu) for l in ell])
    return w, P, (2*ell[:, None] + 1) * P


def cl_to_xi(cl):
    """xi(mu) = sum_ell (2 ell + 1) / (4 pi) cl P_ell(mu), at the quadrature nodes for lmax = len(cl) - 1."""
    _, _, P2 = _quadrature(len(cl) - 1)
    return np.sum(P2 * cl[:, None], axis=0) / (4*np.pi)


def xi_to_cl(xi, lmax):
    """cl = 2 pi int xi(mu) P_ell(mu) dmu, from xi at the quadrature nodes for lmax."""
    w, P, _ = _quadrature(lmax)
    return 2*np.pi * np.sum(w[None, :] * (P * xi[None, :]), axis=1)


def _coefficients(p_i, p_j):
    """(A, a_i a_j, B) of F_G3 for the pair of G3 params p_i, p_j."""
    a_i, b_i, c_i = p_i
    a_j, b_j, c_j = p_j
    beta_i, beta_j   = 1/(1 + c_i), 1/(1 + c_j)
    gamma_i, gamma_j = b_i*beta_i, b_j*beta_j
    return beta_i*beta_j, a_i*a_j, gamma_i*gamma_j + a_j*beta_j*gamma_i + a_i*beta_i*gamma_j


def F_G3(xi_G, p_i, p_j):
    """xi_NG = F(xi_G) for the pair (p_i, p_j)."""
    A, aa, B = _coefficients(p_i, p_j)
    return A*(np.exp(aa*xi_G) - 1) + B*xi_G


def invert_F_G3(xi_NG, p_i, p_j, tol=1e-14, max_iter=100):
    """
    xi_G = F^-1(xi_NG) by Newton's method from xi_G = 1. Targets outside [F(-1), F(1)] give |xi_G| > 1
    and are not clipped (this happens when C_NG has more ell than the variance constraint of the fit).
    """
    A, aa, B = _coefficients(p_i, p_j)
    if not (A > 0 and aa > 0 and B >= 0):
        raise ValueError(f'G3 params outside the regime where F is invertible: {p_i}, {p_j}')
    target = np.asarray(xi_NG, dtype=float)
    xi_G   = np.ones_like(target)
    for _ in range(max_iter):
        e     = np.exp(aa*xi_G)
        step  = (A*(e - 1) + B*xi_G - target) / (A*aa*e + B)
        xi_G  = xi_G - step
        if np.max(np.abs(step)) < tol:
            break
    return xi_G


def cl_NG_to_cl_G(cl_NG, params):
    """
    cl_NG  : (N_bins, N_bins, lmax + 1) C_ell of kappa
    params : (N_bins, 3) G3 params (a, b, c) of each bin
    Returns cl_G with the shape of cl_NG. ell = 0, 1 are set to 1e-20 * identity, so every ell is a
    positive definite matrix (the Cholesky factor in the mocks needs it); truncate the ell range after.
    """
    n_bins = cl_NG.shape[0]
    lmax   = cl_NG.shape[-1] - 1
    cl_G   = np.zeros_like(cl_NG)
    for i in range(n_bins):
        for j in range(i + 1):
            xi_G = invert_F_G3(cl_to_xi(cl_NG[i, j]), params[i], params[j])
            cl_G[i, j] = cl_G[j, i] = xi_to_cl(xi_G, lmax)
    cl_G[:, :, :2] = 1e-20 * np.eye(n_bins)[:, :, None]
    return cl_G
