"""
The forward model: Gaussian C_ell + G3 params -> mock kappa maps, as in KaRMMa.

    x_lm (white)  --L(cl_G), ell <= gen_lmax-->  y_lm  --SHT-->  y  --G3-->  kappa
                  --map2alm, ell <= l_lp, x pixel window-->  --SHT-->  kappa mock

- x_lm: real and imaginary parts N(0, 1) (imaginary part 0 for m = 0), zero for ell < 2.
- y_lm = L^T x_lm / sqrt(2) (times sqrt(2) for the real part at m = 0), with L the upper Cholesky
  factor of cl_G per ell, so <y_lm y*_lm> = cl_G and the y maps have unit variance if cl_G does.
- The last step low-passes kappa to l_lp (= 2 Nside) and applies the pixel window: the mock is then
  comparable with the sims' kappa_lp_pix.

Contents
    generate_xlm      white x_lm for all bins
    correlate         x_lm -> y_lm for a given cl_G
    y_maps            cl_G -> y maps (draws x_lm if none given)
    kappa_maps        y maps -> G3(y) per bin
    pixwin_filter     pixel window evaluated at each alm index up to l_lp
    lowpass_pixwin    kappa map -> low-passed, pixel-window-convolved kappa map
    mock              all of the above: cl_G, params -> kappa mocks

Same output as fitter.mocker.get_y_maps + get_kappa_pixwin for the same np.random seed.
"""
import numpy as np
import healpy as hp
from .g3 import G3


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
