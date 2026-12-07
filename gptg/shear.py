"""
From convergence to what a survey observes: shear (Kaiser-Squires), mask, shape noise, KaRMMa data file.

On the sphere, for each (ell, m),

    gamma^E_lm = -sqrt((ell - 1)(ell + 2) / (ell (ell + 1))) kappa_lm,    gamma^B_lm = 0,

and (gamma_1, gamma_2) = spin-2 inverse SHT of (gamma^E, gamma^B).

Contents
    ks_factor         the KS factor at every alm index up to lmax (0 at ell = 0, 1)
    shear_from_alm    kappa_lm -> (gamma_1, gamma_2) maps
    shear_from_kappa  kappa map -> (gamma_1, gamma_2) maps, band-limited to lmax, optionally masked
    add_shape_noise   gamma + Gaussian shape noise of std sigma per pixel, masked
    save_datafile     the h5 data file KaRMMa reads (N, g1_obs, g2_obs, kappa, mask, theta)

Same output as conv2shear_karmmalike_2 / get_shear / get_g_obs / save_datafile of
create_karmma_dataset.ipynb and source_clustering_shear_noIA.ipynb (there with torch wrappers).
"""
import numpy as np
import healpy as hp


def ks_factor(lmax):
    """-sqrt((ell - 1)(ell + 2) / (ell (ell + 1))) at every alm index up to lmax, 0 at ell = 0."""
    ell, _ = hp.Alm.getlm(lmax)
    fac  = np.zeros(len(ell))
    good = ell > 0
    l    = ell[good].astype(float)
    fac[good] = -np.sqrt((l + 2) * (l - 1) / (l * (l + 1)))
    return fac


def shear_from_alm(klm, nside, lmax):
    """kappa_lm (ell <= lmax) -> (gamma_1, gamma_2) maps at nside."""
    gelm = ks_factor(lmax) * klm
    _, g1, g2 = hp.alm2map([np.zeros_like(gelm), gelm, np.zeros_like(gelm)], nside, lmax=lmax)
    return g1, g2


def shear_from_kappa(kappa, nside, lmax, mask=None):
    """kappa map -> (gamma_1, gamma_2) at nside, band-limited to lmax (SHT with pixel weights), times mask if given."""
    klm    = hp.map2alm(kappa, lmax=lmax, use_pixel_weights=True)
    g1, g2 = shear_from_alm(klm, nside, lmax)
    if mask is not None:
        g1, g2 = g1 * mask, g2 * mask
    return g1, g2


def add_shape_noise(g1, g2, sigma, mask):
    """g (n_bins, npix) + N(0, sigma) per pixel (sigma (n_bins, npix)), times mask. Uses the global np.random state."""
    g1_obs, g2_obs = np.zeros_like(g1), np.zeros_like(g1)
    for i in range(len(g1)):
        g1_obs[i] = np.random.normal(g1[i], sigma[i]) * mask
        g2_obs[i] = np.random.normal(g2[i], sigma[i]) * mask
    return g1_obs, g2_obs


def save_datafile(N, g1_obs, g2_obs, mask, kappa, theta, outpath):
    """The KaRMMa data file: source counts N, observed shear, mask, true kappa, cosmology theta."""
    import h5py
    with h5py.File(outpath, 'w') as hf:
        hf.create_dataset('N',      data=N)
        hf.create_dataset('g1_obs', data=g1_obs)
        hf.create_dataset('g2_obs', data=g2_obs)
        hf.create_dataset('kappa',  data=kappa)
        hf.create_dataset('mask',   data=mask)
        hf.create_dataset('theta',  data=theta)
