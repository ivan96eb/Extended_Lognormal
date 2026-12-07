"""
Observed shear with source clustering (and optionally NLA intrinsic alignments), from the Gower St shells.
Exploration only: not used by the training-set builder.

The sources of bin j sit in the shells with weights n_s^j (fraction of n_j(z) inside shell s), and
their number density follows the matter, 1 + b delta_s. The observed shear is the source-weighted
average along each line of sight:

    gamma_obs^j = sum_s n_s^j (1 + b delta_s) (gamma_WL,s + gamma_IA,s) / sum_s n_s^j (1 + b delta_s)

gamma_WL,s, gamma_IA,s: KS shear of the lensing and NLA convergence of a source plane at shell s
(top-hat n(z) over the shell). Per shell, kappa_s and delta_s are taken to Nside like kappa_lp_pix
(ud_grade, low-pass to l_lp), the shear is masked, and 1 + b delta_s is clipped at 0.
With b = 0 this is the n(z)-weighted average of the per-shell shear, i.e. the shear of kappa_hr
(up to the shell discretisation of the source planes).

Contents
    source_plane_weights   lensing and IA shell weights of a source plane at each shell
    shell_fractions        n_s^j: fraction of each bin's n(z) in each shell
    observed_shear         gamma_obs (n_bins, npix) for a mask, source bias b and (A1, eta, Delta z)

Same output as SourceClusteringMapMaker.get_observed_shear_source_clustering of
source_clustering_shear_noIA.ipynb.
"""
import numpy as np
import healpy as hp
import pyccl
from scipy.interpolate import interp1d
from scipy.integrate import cumulative_trapezoid
from .sims import kappa_lp_pix
from .nz import shift_nz_all
from .shear import shear_from_kappa
from .config import NSIDE, L_LP


def trapz_shell_weights(sim, kernel):
    """Integral of kernel(chi) over each shell, trapezoid on sim.chi (fast; sim.shell_weights uses quad)."""
    cum = cumulative_trapezoid(kernel, sim.chi, initial=0.0)
    return np.diff(np.interp(sim.chi_edges, sim.chi, cum))


def _top_hat(sim, s):
    """n(z) = 1 inside shell s on sim.Z_GRID (nearest grid point if the shell is narrower than the grid)."""
    z        = sim.Z_GRID
    zlo, zhi = sorted((sim.z_edges[s], sim.z_edges[s + 1]))
    top      = ((z >= zlo) & (z < zhi)).astype(float)
    if top.sum() == 0:
        top[np.argmin(np.abs(z - 0.5 * (sim.z_edges[s] + sim.z_edges[s + 1])))] = 1.0
    return top


def source_plane_weights(sim, eta=0., ia=True):
    """
    (W_wl, W_ia), each (n_shells, n_shells): row s is the weight vector over the shells (as in
    kappa = W @ sim.delta) for sources at shell s. W_ia without the prefactor C_ia (sim.ia_amplitude);
    None if ia=False.
    """
    z, n  = sim.Z_GRID, sim.n_shells
    W_wl  = np.empty((n, n))
    W_ia  = np.empty((n, n)) if ia else None
    z_fac = sim.nla_z_factor(eta) if ia else None
    for s in range(n):
        top     = _top_hat(sim, s)
        W_wl[s] = trapz_shell_weights(sim, pyccl.WeakLensingTracer(sim.cosmo, dndz=(z, top)).get_kernel(sim.chi)[0])
        if ia:
            k_ia    = pyccl.NumberCountsTracer(sim.cosmo, dndz=(z, top), bias=(z, np.ones_like(top)),
                                               has_rsd=False).get_kernel(sim.chi)[0]
            W_ia[s] = trapz_shell_weights(sim, k_ia * z_fac)
    return W_wl, W_ia


def shell_fractions(sim, delta_z=None):
    """n_s^j (n_bins, n_shells): fraction of n_j(z) (shifted by delta_z; None = no shift) inside shell s."""
    nz   = sim.nz if delta_z is None else shift_nz_all(sim.nz, delta_z)
    nz_s = np.zeros((len(nz), sim.n_shells))
    for j, (z, n) in enumerate(nz):
        f    = interp1d(z, n, bounds_error=False, fill_value=0.0)
        norm = np.trapezoid(n, z)
        for s in range(sim.n_shells):
            zlo, zhi   = sorted((sim.z_edges[s], sim.z_edges[s + 1]))
            zz         = np.linspace(zlo, zhi, 32)
            nz_s[j, s] = np.trapezoid(f(zz), zz) / norm
    return nz_s


def observed_shear(sim, mask, source_bias=1.0, A1=0., eta=0., delta_z=None, nside=NSIDE, l_lp=L_LP):
    """
    Noise-free observed shear with source clustering: (g1, g2) each (n_bins, npix at nside), and n_s^j.
    sim: a gptg.sims.GowerStSim. mask: (npix,) at nside. A1 = 0 switches IA off.
    """
    use_ia     = A1 != 0
    W_wl, W_ia = source_plane_weights(sim, eta, ia=use_ia)
    nz_s       = shell_fractions(sim, delta_z)
    C_ia       = sim.ia_amplitude(A1)
    n_bins     = len(nz_s)
    npix       = hp.nside2npix(nside)
    g1, g2, den = np.zeros((n_bins, npix)), np.zeros((n_bins, npix)), np.zeros((n_bins, npix))

    for s in np.where(nz_s.max(axis=0) > 0)[0]:                  # shells that hold sources
        kappa_s = W_wl[s] @ sim.delta
        if use_ia:
            kappa_s = kappa_s + C_ia * (W_ia[s] @ sim.delta)
        g1s, g2s = shear_from_kappa(kappa_lp_pix(kappa_s, nside, l_lp), nside, l_lp, mask)
        mod      = np.clip(1.0 + kappa_lp_pix(source_bias * sim.delta[s], nside, l_lp), 0.0, None)
        for j in range(n_bins):
            g1[j]  += nz_s[j, s] * mod * g1s
            g2[j]  += nz_s[j, s] * mod * g2s
            den[j] += nz_s[j, s] * mod
    return g1 / den, g2 / den, nz_s
