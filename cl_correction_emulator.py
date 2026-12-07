"""
Per-cosmology correction of theory convergence C_ell so that they match a suite of simulations.

Given, for N simulations at different cosmologies,
    C_th[n, i, j, ell]   theory C_ell (e.g. HMcode2020, convergence tracer), ell = 0 .. ellmax
    C_sim[n, i, j, ell]  C_ell measured on the simulated maps (same shapes)
    W[ell]               pixel window of the simulated maps (e.g. healpy.pixwin(1024))
    theta[n, p]          cosmological parameters of each simulation
this trains a smooth correction b_ij(ell; theta) such that

    C_sim  ~=  C_th * b * W^2 .

Only the auto spectra are fitted. The cross spectra get b_ij = sqrt(b_ii b_jj), which keeps the theory's
correlation coefficient between bins.

Algorithm (all on autos, ell >= l_min; b = 1 below l_min):
  1. R = C_sim / (C_th W^2), averaged in n_bands log-spaced ell bands with weights (2 ell + 1); take log R.
  2. Smooth each sim's band values in log ell with a cubic B-spline (n_knots interior knots), fitted by
     weighted least squares with weights 1 / sigma^2, where sigma = sqrt(2 / sum_band(2 ell + 1)) is the
     Gaussian (cosmic-variance) noise of the band.
  3. Subtract the mean over sims, divide by sigma (whitening), stack all bins into one vector per sim,
     and do a PCA over sims. Keep n_pc components.
  4. Fit each component's amplitude with a full quadratic polynomial in the standardized parameters
     (1 + p + p(p+1)/2 coefficients; 28 for 6 parameters).
  5. Prediction at theta: amplitudes -> band values of log b -> linear interpolation in log ell to every
     ell >= l_min (constant beyond the first / last band centre) -> b = exp(.).

Defaults (l_min = 20, n_bands = 24, n_knots = 4, n_pc = 2) are the ones validated on 191 Gower St
simulations (4 tomographic bins, Nside 1024, ellmax = 895) with theta = (Omega_m, S8, w, omega_b, h, n_s).
There, for ell >= 100, the corrected sim/theory ratio has mean within +-0.1-0.2% of 1 and a scatter over
sims of 0.5-1.3% (about twice the Gaussian noise of one sim, i.e. the sims' own sample variance).

Usage:
    from cl_correction_emulator import train_cl_correction, ClCorrection
    corr = train_cl_correction('cl_theory.npy', 'cl_sims.npy', healpy.pixwin(1024), theta)
    b    = corr(theta_new)             # (n_bins, n_bins, ellmax + 1); or (m, n_bins, n_bins, ellmax + 1)
    cl_corrected = cl_theory_new * b
    corr.save('cl_correction.npz');  corr = ClCorrection.load('cl_correction.npz')

or from the command line (pixwin.npy e.g. from np.save('pixwin.npy', healpy.pixwin(1024))):
    python cl_correction_emulator.py cl_theory.npy cl_sims.npy pixwin.npy theta.npy --out cl_correction.npz

Requires numpy and scipy (>= 1.8, for BSpline.design_matrix).
"""
import argparse
import os
from itertools import combinations_with_replacement

import numpy as np
from scipy.interpolate import BSpline


def _load(x):
    return np.load(x) if isinstance(x, (str, os.PathLike)) else np.asarray(x, dtype=float)


def quadratic_features(z):
    """(m, p) standardized parameters -> (m, 1 + p + p(p+1)/2): 1, z_a, z_a z_b (a <= b)."""
    p = z.shape[1]
    return np.column_stack([np.ones(len(z))] + [z[:, a] for a in range(p)]
                           + [z[:, a] * z[:, b] for a, b in combinations_with_replacement(range(p), 2)])


class ClCorrection:
    """
    The trained correction. Call it with one parameter vector (p,) or several (m, p); it returns
    b_ij(ell) of shape (n_bins, n_bins, ellmax + 1), or (m, n_bins, n_bins, ellmax + 1).
    Multiply the theory C_ell by it (the pixel window is not included in b).
    """
    def __init__(self, theta_mean, theta_std, coef, components, mean, sigma, ell_centres, l_min, ellmax):
        self.theta_mean  = np.asarray(theta_mean)    # (p,)   standardization of the parameters
        self.theta_std   = np.asarray(theta_std)     # (p,)
        self.coef        = np.asarray(coef)          # (n_features, n_pc)   quadratic fit of the PC amplitudes
        self.components  = np.asarray(components)    # (n_pc, n_bins * n_bands)
        self.mean        = np.asarray(mean)          # (n_bins, n_bands)   mean over sims of smoothed log R
        self.sigma       = np.asarray(sigma)         # (n_bins, n_bands)   Gaussian noise of log R per band
        self.ell_centres = np.asarray(ell_centres)   # (n_bands,)          (2 ell + 1)-weighted band centres
        self.l_min       = int(l_min)
        self.ellmax      = int(ellmax)

    def log_bands(self, theta):
        """(m, p) parameters -> (m, n_bins, n_bands) predicted log b at the band centres."""
        z   = (np.atleast_2d(theta) - self.theta_mean) / self.theta_std
        amp = quadratic_features(z) @ self.coef
        return (amp @ self.components).reshape(len(z), *self.mean.shape) * self.sigma + self.mean

    def auto(self, theta):
        """b_ii(ell): (n_bins, ellmax + 1), or (m, n_bins, ellmax + 1) for several parameter vectors."""
        single = np.ndim(theta) == 1
        lb     = self.log_bands(theta)
        ell    = np.arange(self.ellmax + 1)
        hi     = ell >= self.l_min
        log_b  = np.zeros(lb.shape[:2] + (len(ell),))
        x, xp  = np.log(ell[hi]), np.log(self.ell_centres)
        for m in range(lb.shape[0]):
            for i in range(lb.shape[1]):
                log_b[m, i, hi] = np.interp(x, xp, lb[m, i])
        b = np.exp(log_b)
        return b[0] if single else b

    def __call__(self, theta):
        b = self.auto(theta)
        return np.sqrt(b[..., :, None, :] * b[..., None, :, :])

    def save(self, path):
        np.savez(path, theta_mean=self.theta_mean, theta_std=self.theta_std, coef=self.coef,
                 components=self.components, mean=self.mean, sigma=self.sigma, ell_centres=self.ell_centres,
                 l_min=self.l_min, ellmax=self.ellmax)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(**{k: d[k] for k in d.files})


def train_cl_correction(theory_cl, sim_cl, pixwin, theta, l_min=20, n_bands=24, n_knots=4, n_pc=2, verbose=True):
    """
    Train the correction.

    theory_cl, sim_cl : paths to .npy files, or arrays, of shape (N_sims, n_bins, n_bins, ellmax + 1);
                        index = ell, starting at ell = 0. The same sim in the same row of both.
    pixwin            : pixel window W_ell of the simulated maps (array or .npy path), length >= ellmax + 1;
                        e.g. healpy.pixwin(1024). The fit is to C_sim / (C_th W^2).
    theta             : cosmological parameters (array or .npy path), (N_sims, p). The correction is
                        quadratic in these, so the choice matters (we used Omega_m, S8, w, omega_b, h, n_s).
    l_min             : b = 1 below this ell.
    n_bands           : number of log-spaced ell bands between l_min and ellmax + 1.
    n_knots           : interior knots of the cubic B-spline in log ell.
    n_pc              : number of principal components kept.

    Sims with any non-finite value in C_sim, C_th or theta are dropped. Returns a ClCorrection.
    """
    cl_th, cl_sim = _load(theory_cl), _load(sim_cl)
    W, theta      = _load(pixwin), _load(theta)
    if cl_th.shape != cl_sim.shape or cl_th.ndim != 4:
        raise ValueError(f'theory {cl_th.shape} and sims {cl_sim.shape} must have the same shape (N, n_bins, n_bins, n_ell)')
    if theta.ndim != 2 or len(theta) != len(cl_th):
        raise ValueError(f'theta must be (N_sims, p) with N_sims = {len(cl_th)}; got {theta.shape}')
    n_bins, n_ell = cl_th.shape[1], cl_th.shape[-1]
    ellmax = n_ell - 1
    if len(W) < n_ell:
        raise ValueError(f'pixwin has {len(W)} entries, need ellmax + 1 = {n_ell}')
    W = W[:n_ell]

    # sims kept, autos only, ell >= l_min
    ok = (np.all(np.isfinite(cl_th), axis=(1, 2, 3)) & np.all(np.isfinite(cl_sim), axis=(1, 2, 3))
          & np.all(np.isfinite(theta), axis=1))
    ell  = np.arange(n_ell)
    hi   = ell >= l_min
    diag = np.arange(n_bins)
    R    = cl_sim[ok][:, diag, diag][..., hi] / (cl_th[ok][:, diag, diag][..., hi] * W[hi]**2)   # (N, n_bins, n_hi)
    th   = theta[ok]
    N    = len(th)

    # 1. bands, (2 ell + 1)-weighted; Gaussian noise of a band average of R: sqrt(2 / sum(2 ell + 1))
    edges   = np.unique(np.round(np.geomspace(l_min, ellmax + 1, n_bands + 1)).astype(int))
    ell_hi  = ell[hi]
    w       = 2. * ell_hi + 1
    in_band = [(ell_hi >= a) & (ell_hi < b) for a, b in zip(edges[:-1], edges[1:])]
    avg     = lambda x: np.stack([(x[..., s] * w[s]).sum(-1) / w[s].sum() for s in in_band], -1)
    ell_c   = avg(ell_hi.astype(float))
    sigma   = np.sqrt(2. / np.array([w[s].sum() for s in in_band]))                          # (n_bands,)
    logR    = np.log(avg(R))                                                                 # (N, n_bins, n_bands)
    sigma   = np.broadcast_to(sigma, (n_bins, len(sigma))).copy()

    # 2. weighted least-squares cubic B-spline in log ell, evaluated back at the band centres
    lo, up = np.log(l_min), np.log(ellmax + 1)
    knots  = np.r_[[lo] * 4, np.linspace(lo, up, n_knots + 2)[1:-1], [up] * 4]
    B      = BSpline.design_matrix(np.log(ell_c), knots, 3).toarray()
    S      = np.stack([B @ np.linalg.solve(B.T @ (B / sigma[i, :, None]**2), B.T / sigma[i]**2) for i in range(n_bins)])
    logR_s = np.einsum('ibc,nic->nib', S, logR)

    # 3. PCA of the whitened, smoothed values
    mean = logR_s.mean(0)
    Y    = ((logR_s - mean) / sigma).reshape(N, -1)
    _, s, Vt = np.linalg.svd(Y, full_matrices=False)
    V    = Vt[:n_pc]

    # 4. quadratic fit of the amplitudes in the standardized parameters
    t_mean, t_std = th.mean(0), th.std(0)
    X    = quadratic_features((th - t_mean) / t_std)
    coef = np.linalg.pinv(X) @ (Y @ V.T)

    corr = ClCorrection(t_mean, t_std, coef, V, mean, sigma, ell_c, l_min, ellmax)

    if verbose:
        lam = s**2 / (N - 1)
        print(f'{N} sims used ({len(ok) - N} dropped for non-finite values); {len(ell_c)} bands, ell {l_min}..{ellmax}; '
              f'{X.shape[1]} quadratic terms in {th.shape[1]} parameters')
        print(f'PCA eigenvalues (1 = Gaussian noise): {np.round(lam[:6], 1)}; kept {n_pc}')
        with np.errstate(divide='ignore', invalid='ignore'):     # theory C_ell = 0 at ell = 0, 1; not used below
            R_all = cl_sim[ok][:, diag, diag] / (cl_th[ok][:, diag, diag] * W**2)
        R_cor = R_all / corr.auto(th)
        print('sim / theory - 1 in %, mean / scatter over sims (in sample), autos:')
        for a, b in [(100, 300), (300, 512), (512, 768), (768, ellmax + 1)]:
            if a > ellmax:
                continue
            s_ = slice(a, min(b, ellmax + 1))
            wb = 2. * ell[s_] + 1
            band = lambda x: (x[..., s_] * wb).sum(-1) / wb.sum()
            raw, cor = band(R_all), band(R_cor)
            print(f'  ell [{a},{min(b, ellmax + 1)}): ' + '  '.join(
                f'bin {i+1} raw {100*(raw[:, i].mean()-1):+.2f}/{100*raw[:, i].std():.2f} '
                f'corrected {100*(cor[:, i].mean()-1):+.2f}/{100*cor[:, i].std():.2f}' for i in range(n_bins)))
    return corr


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Train the per-cosmology C_ell correction and save it to an .npz file.')
    p.add_argument('theory_cl', help='.npy, (N_sims, n_bins, n_bins, ellmax + 1), theory C_ell')
    p.add_argument('sim_cl',    help='.npy, same shape, C_ell of the simulations')
    p.add_argument('pixwin',    help='.npy, pixel window of the simulated maps, e.g. healpy.pixwin(1024)')
    p.add_argument('theta',     help='.npy, (N_sims, p), cosmological parameters of the simulations')
    p.add_argument('--out', default='cl_correction.npz', help='where to save the trained correction')
    p.add_argument('--l_min', type=int, default=20)
    p.add_argument('--n_bands', type=int, default=24)
    p.add_argument('--n_knots', type=int, default=4)
    p.add_argument('--n_pc', type=int, default=2)
    a = p.parse_args()
    corr = train_cl_correction(a.theory_cl, a.sim_cl, a.pixwin, a.theta, a.l_min, a.n_bands, a.n_knots, a.n_pc)
    corr.save(a.out)
    print(f'saved to {a.out}; load with ClCorrection.load("{a.out}") and call it with a parameter vector')
