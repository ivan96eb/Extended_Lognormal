"""
Gower St simulations: cosmology, density shells, and the convergence maps built from them.

kappa of tomographic bin i (Born approximation, Nside 1024) is a weighted sum of the density
contrast of the lightcone shells,

    kappa_hr_i = sum_s W_is delta_s,    W_is = integral over shell s of the lensing kernel q_i(chi) dchi,

so changing n(z) (e.g. a photo-z shift) only changes the weights W, and the shells are loaded once.

From kappa_hr, at Nside 256:
    fit_target     band-limited to 3*Nside - 1, divided by healpy's Nside-1024 pixel window, and evaluated at
                   Nside 256 (no pixel averaging); the G3 fit of the old-approach route is done on this map.
                   Dividing out W_1024 makes it the window-free field that G3(y) stands for in the forward model,
                   so its variance is the one of the variance constraint (theory C_ell, ell <= 3*Nside - 1;
                   without it the fit target is ~1.4% lower in every bin). Same window as the C_ell correction b.
    kappa_lp_pix   ud_grade to Nside 256 (pixel averaging, i.e. the pixel window), then low-passed to
                   ell <= 2*Nside; this is what the mocks are calibrated against.

Contents
    cosmology_params   (Omega_m, sigma8, w, omega_b, h, n_s, m_nu) of a sim
    ccl_cosmology      pyccl Cosmology of those params
    GowerStSim         one sim: shells loaded once, kappa_hr(Delta z);
                       kappa_ia(A1, eta, Delta z) adds NLA intrinsic alignments (exploration only)
    fit_target, kappa_lp_pix

Intrinsic alignments (NLA), from the same shells:
    kappa_IA_i = C_ia sum_s W_IA_is delta_s,   C_ia = -A1 C1 rho_crit Omega_m,
    W_IA_is = integral over shell s of n_i(z) dz/dchi ((1+z)/(1+z0))^eta / D(z) dchi.
The training-set builder does not use this; kappa_hr is unchanged.
"""
import os
import numpy as np
import healpy as hp
import pyccl
from scipy.interpolate import interp1d
from scipy.integrate import quad
from .config import SIM_DIR, COSMO_PATH
from .nz import shift_nz_all

# NLA intrinsic alignments (Bridle & King 2007; convention of 1811.06989 Eq. 15):
# C1 rho_crit = 5e-14 h^-2 Msun^-1 Mpc^3 x 2.775e11 h^2 Msun Mpc^-3 (CCL's use_A_ia gives 0.013875)
IA_C1_RHOCRIT = 0.013877
IA_Z0         = 0.62       # pivot redshift of the ((1+z)/(1+z0))^eta evolution


def cosmology_params(ID):
    """(Omega_m, sigma8, w, omega_b, h, n_s, m_nu) of sim ID (1-indexed)."""
    return np.load(COSMO_PATH)[ID - 1]


def ccl_cosmology(params):
    Omega_m, sigma8, w, omega_b, h, n_s, m_nu = params
    Omega_b = omega_b / h / h        # same expression as fitter/ (bit for bit)
    return pyccl.Cosmology(Omega_c=Omega_m - Omega_b, Omega_b=Omega_b, h=h, n_s=n_s, sigma8=sigma8,
                           w0=w, m_nu=m_nu, transfer_function='boltzmann_camb')


class GowerStSim:
    """
    One Gower St simulation. The density shells are loaded at construction (a few GB, ~1 min);
    kappa_hr(Delta z) is then a matrix product.

    Shells: files run.<step>.lightcone.npy (particle counts per Nside-1024 pixel), skipping files
    marked 'incomplete'. z_values.txt gives, for each step, the redshift range of its shell. The
    shell edges used are the low-z edges of all shells; shell s spans [edge_s, edge_s+1], so the
    highest-z shell (whose far edge is not in the list) is not used.
    """
    Z_GRID = np.linspace(0., 3., 1000)   # z grid on which the lensing kernels are evaluated

    def __init__(self, ID, nz):
        self.ID           = ID
        self.nz           = nz
        self.cosmo_params = cosmology_params(ID)
        self.cosmo        = ccl_cosmology(self.cosmo_params)

        simdir = os.path.join(SIM_DIR, f'sim{ID:05}')
        files  = sorted([f for f in os.listdir(simdir)
                         if f[:3] == 'run' and f[-3:] == 'npy' and 'incomplete' not in f.split('.')],
                        reverse=True)                                  # descending step = ascending z
        steps  = [int(f.split('.')[1]) for f in files]

        # z_values.txt columns: step, z_far, z_near, ...; row k is step k + 1
        z_table  = np.genfromtxt(os.path.join(simdir, 'z_values.txt'), skip_header=1, delimiter=',')
        z_far, z_near = z_table[:, 1], z_table[:, 2]
        z_max    = z_far[steps[-1]]                                    # = z_near of the highest-z shell
        z_edges  = z_near[[s - 1 for s in steps]]
        self.z_edges = z_edges[z_edges <= z_max]

        self.chi       = pyccl.comoving_radial_distance(self.cosmo, 1. / (1. + self.Z_GRID))
        self.chi_edges = pyccl.comoving_radial_distance(self.cosmo, 1. / (1. + self.z_edges))
        self.n_shells  = len(self.chi_edges) - 1

        delta = []
        for f in files[:-1]:
            counts = np.load(os.path.join(simdir, f))
            delta.append(counts / counts.mean() - 1.)
        self.delta = np.array(delta)                                  # (n_shells, npix at Nside 1024)

    def shell_weights(self, kernel):
        """Integral of a kernel q(chi) (on self.chi) over each shell."""
        q = interp1d(self.chi, kernel)
        return np.array([quad(q, self.chi_edges[s], self.chi_edges[s + 1])[0] for s in range(self.n_shells)])

    def lensing_weights(self, delta_z=None):
        """W (n_bins, n_shells) for the n(z) shifted by delta_z (None = no shift)."""
        nz = self.nz if delta_z is None else shift_nz_all(self.nz, delta_z)
        kernels = [pyccl.WeakLensingTracer(self.cosmo, dndz=(n[0], n[1])).get_kernel(self.chi)[0] for n in nz]
        return np.array([self.shell_weights(k) for k in kernels])

    def kappa_hr(self, delta_z=None):
        """kappa maps (n_bins, npix) at Nside 1024 for the n(z) shifted by delta_z."""
        return self.lensing_weights(delta_z) @ self.delta

    # ---- Intrinsic alignments (NLA). Exploration only: not used by the training-set builder. ----

    def ia_weights(self, delta_z=None, eta=0.):
        """
        NLA shell weights W_IA (n_bins, n_shells), without the constant prefactor:
        W_IA_is = integral over shell s of  n_i(z) dz/dchi * ((1+z)/(1+z0))^eta / D(z)  dchi,
        with n_i shifted by delta_z (None = no shift). The n(z) kernel is CCL's number-counts
        kernel with bias 1 and no RSD.
        """
        nz      = self.nz if delta_z is None else shift_nz_all(self.nz, delta_z)
        kernels = [pyccl.NumberCountsTracer(self.cosmo, dndz=(n[0], n[1]), bias=(n[0], np.ones_like(n[0])),
                                            has_rsd=False).get_kernel(self.chi)[0] for n in nz]
        z_fac   = self.nla_z_factor(eta)
        return np.array([self.shell_weights(k * z_fac) for k in kernels])

    def nla_z_factor(self, eta=0.):
        """((1+z)/(1+z0))^eta / D(z) on Z_GRID: the NLA redshift dependence folded into the IA kernels."""
        D = pyccl.growth_factor(self.cosmo, 1. / (1. + self.Z_GRID))
        return ((1. + self.Z_GRID) / (1. + IA_Z0))**eta / D

    def ia_amplitude(self, A1):
        """NLA prefactor C_ia = -A1 C1 rho_crit Omega_m (z-dependence is in ia_weights)."""
        return -A1 * IA_C1_RHOCRIT * self.cosmo_params[0]

    def kappa_ia(self, A1, eta=0., delta_z=None):
        """
        IA contribution to kappa (n_bins, npix) at Nside 1024: C_ia W_IA @ delta.
        The observed (lensing + IA) map is kappa_hr(delta_z) + kappa_ia(A1, eta, delta_z).
        """
        return self.ia_amplitude(A1) * (self.ia_weights(delta_z, eta) @ self.delta)


def fit_target(kappa_hr, nside=256, lmax=3*256 - 1):
    """
    kappa_hr band-limited to lmax, divided by healpy's pixel window of kappa_hr's own Nside (1024), and evaluated
    at nside: the old route's G3 fit target, i.e. the window-free field up to lmax (see the module docstring).
    """
    alm = hp.map2alm(kappa_hr, lmax=lmax, use_pixel_weights=True)
    alm = hp.almxfl(alm, 1 / hp.pixwin(hp.npix2nside(len(kappa_hr)), lmax=lmax))
    return hp.alm2map(alm, nside, lmax=lmax)


def kappa_lp_pix(kappa_hr, nside=256, l_lp=2*256):
    """kappa_hr pixel-averaged to nside (ud_grade), then low-passed to l_lp: what the mocks are compared to."""
    return hp.alm2map(hp.map2alm(hp.ud_grade(kappa_hr, nside), l_lp), nside)
