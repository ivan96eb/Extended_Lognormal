"""
The forward model: Gaussian C_ell + G3 params -> mock kappa maps, as in KaRMMa.

    x_lm (white)  --L(cl_G), ell <= gen_lmax-->  y_lm  --SHT-->  y  --G3-->  kappa
                  --map2alm, ell <= l_lp, x pixel window-->  --SHT-->  kappa mock

- x_lm: real and imaginary parts N(0, 1) (imaginary part 0 for m = 0), zero for ell < 2.
- y_lm = L^T x_lm / sqrt(2) (times sqrt(2) for the real part at m = 0), with L the upper Cholesky
  factor of cl_G per ell, so <y_lm y*_lm> = cl_G and the y maps have unit variance if cl_G does.
- The last step low-passes kappa to l_lp (= 2 Nside) and applies the pixel window: the mock is then
  comparable with the sims' kappa_lp_pix.
- The pixel window is an EFFECTIVE window, measured (pixel_window below; config.PW_PATH): a_lm factor, so
  C_ell^mock = W_ell^2 C_ell. It covers two things the sims' kappa_lp_pix contains: the pixel average at
  Nside, and the power that pixel averaging folds back to ell <= l_lp from ell' > 3 Nside. The forward model
  cannot make the second one itself (y stops at gen_lmax = 3 Nside - 1), and healpy's hp.pixwin (pixelization
  only) leaves the mocks 4.6-7.8% low at ell 400-512 (1.8-2.7% at 300-400) vs kappa_lp_pix. The empirical
  window cuts that to -1.2..+1.7% (<= 0.6% below ell 400), the rest depending on cosmology (9 sims checked).

Contents
    generate_xlm      white x_lm for all bins
    correlate         x_lm -> y_lm for a given cl_G
    y_maps            cl_G -> y maps (draws x_lm if none given)
    kappa_maps        y maps -> G3(y) per bin
    pixel_window      W_ell of the mocks: the empirical effective window (pixelization + aliasing)
    smooth_window     de-noise a measured window (log-bin average + linear interpolation); make_pixel_window.py
    pixwin_filter     pixel window evaluated at each alm index up to l_lp
    lowpass_pixwin    kappa map -> low-passed, pixel-window-convolved kappa map
    mock              all of the above: cl_G, params -> kappa mocks

Same output as fitter.mocker.get_y_maps + get_kappa_pixwin for the same np.random seed.
"""
import numpy as np
import healpy as hp
from scipy.interpolate import interp1d
from .g3 import G3
from .config import PW_PATH


def generate_xlm(n_bins, lmax):
    """White x_lm, (n_bins, n_alm) complex, drawn with the global np.random state (seed it for repeatable mocks)."""
    ell, emm = hp.Alm.getlm(lmax)
    xlm_real = np.zeros((n_bins, len(ell)))
    xlm_imag = np.zeros_like(xlm_real)
    xlm_real[:, ell > 1]              = np.random.normal(size=(n_bins, (ell > 1).sum()))
    xlm_imag[:, (ell > 1) & (emm > 0)] = np.random.normal(size=(n_bins, ((ell > 1) & (emm > 0)).sum()))
    return xlm_real + 1j * xlm_imag


def correlate(xlm, cl_G, lmax):
    """y_lm = L^T x_lm / sqrt(2) per ell (real part at m = 0 times sqrt(2)); L = upper Cholesky factor of cl_G."""
    n_bins   = xlm.shape[0]
    ell, emm = hp.Alm.getlm(lmax)
    L        = np.linalg.cholesky(cl_G.T).T          # (n_bins, n_bins, n_ell), upper: cl_G = L^T L
    Lt       = np.swapaxes(L[:, :, ell], 0, 1)       # Lt[i, j] = L[j, i] at the ell of each alm
    y_real   = np.zeros_like(xlm.real)
    y_imag   = np.zeros_like(xlm.imag)
    for i in range(n_bins):
        for j in range(n_bins):
            y_real[i] += Lt[i, j] * xlm.real[j]
            y_imag[i] += Lt[i, j] * xlm.imag[j]
    y_real /= np.sqrt(2.)
    y_imag /= np.sqrt(2.)
    y_real[:, emm == 0] *= np.sqrt(2)
    return y_real + 1j * y_imag


def y_maps(cl_G, nside, gen_lmax, xlm=None):
    """Gaussian maps y (n_bins, npix) with power spectrum cl_G (ell <= gen_lmax). Draws x_lm if xlm is None."""
    if xlm is None:
        xlm = generate_xlm(cl_G.shape[0], gen_lmax)
    ylm = correlate(xlm, cl_G, gen_lmax)
    return np.array([hp.alm2map(np.ascontiguousarray(ylm[i]), nside, lmax=gen_lmax, pol=False)
                     for i in range(len(ylm))])


def kappa_maps(y, params):
    """kappa_i = G3(y_i | params_i) for each bin."""
    return np.array([G3(y[i], params[i]) for i in range(len(y))])


def pixel_window(nside, lmax, path=PW_PATH):
    """
    W_ell, ell = 0 .. lmax, the mocks apply at nside: the empirical effective window in path (a_lm level;
    pixelization + aliasing from ell' > 3 nside, see the module docstring). Not healpy's hp.pixwin.
    """
    w = np.load(path)
    if len(w) != 3 * nside or lmax >= len(w):
        raise ValueError(f'{path} has {len(w)} multipoles: not a window for Nside {nside} up to lmax {lmax}')
    return w[:lmax + 1]


def smooth_window(w, n_ellbin=30):
    """
    De-noise a measured window w (ell = 0 .. lmax): average it in n_ellbin log-spaced ell bins from ell = 2 to lmax
    (rounded integer edges, duplicates dropped; bin [l0, l1) at ell (l0 + l1 - 1) / 2), then interpolate linearly
    through the bin values at every ell, extrapolating linearly outside them. Bins with values <= 0 or non-finite
    are skipped. Used by make_pixel_window.py; same output as smooth_pixwin in archive/pixwin.py.
    """
    lmax  = len(w) - 1
    edges = np.unique(np.clip(np.round(np.logspace(np.log10(2), np.log10(lmax), n_ellbin + 1)).astype(int), 0, lmax))
    l0, l1 = edges[:-1], edges[1:]
    w_bin  = np.array([np.mean(w[a:b]) if b > a else w[a] for a, b in zip(l0, l1)])
    ell_bin = np.where(l1 > l0, 0.5 * (l0 + l1 - 1), l0)
    ok = (w_bin > 0) & np.isfinite(w_bin)
    return interp1d(ell_bin[ok], w_bin[ok], kind='linear', fill_value='extrapolate')(np.arange(lmax + 1))


def pixwin_filter(pixwin, l_lp):
    """Pixel window pixwin[ell] evaluated at every alm index up to l_lp (healpy ordering)."""
    ell, _ = hp.Alm.getlm(l_lp)
    return pixwin[ell]


def lowpass_pixwin(kappa, pw_filter, nside, l_lp):
    """One map: alm up to l_lp, times the pixel window filter (from pixwin_filter), back to a map."""
    klm = hp.map2alm(kappa, lmax=l_lp) * pw_filter
    return hp.alm2map(klm, nside)


def mock(cl_G, params, nside, gen_lmax, l_lp, pixwin, xlm=None):
    """
    kappa mocks (n_bins, npix) for Gaussian spectra cl_G (n_bins, n_bins, >= gen_lmax + 1) and G3 params
    (n_bins, 3): y up to gen_lmax, G3, then low-pass to l_lp with the pixel window pixwin[ell].
    """
    k         = kappa_maps(y_maps(cl_G[:, :, :gen_lmax + 1], nside, gen_lmax, xlm), params)
    pw_filter = pixwin_filter(pixwin, l_lp)
    return np.array([lowpass_pixwin(k[i], pw_filter, nside, l_lp) for i in range(len(k))])
