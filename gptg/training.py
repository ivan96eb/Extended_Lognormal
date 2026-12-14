"""
One Gower St sim through the old-approach route: what goes into the KaRMMa training data.

At any Delta z:
  1. kappa_hr(Delta z) from the shells; fit target = kappa band-limited to gen_lmax at Nside.
  2. Theory C_ell of kappa up to ellmax (theory.Theory); var = its variance at ell <= gen_lmax.
  3. Weighted, variance-constrained G3 fit of (a, b) to the fit target (c from var).
  4. (a, b) = fit + calibration shift delta (found once, at Delta z = 0, against kappa_lp_pix).
  5. cl_G = Gaussianized theory C_ell (all of ellmax), kept at ell <= gen_lmax.

The mocks of this route (mocks.mock) are y up to gen_lmax, G3(y), then low-pass to l_lp with the pixel
window; the calibration makes their PDF match kappa_lp_pix at Delta z = 0, and the same delta is used
at every Delta z.

Same values as OldForwardModel in build_training_set_old_approach.py (removed in ecdfe0a).
"""
import numpy as np
import healpy as hp
from .sims import GowerStSim, fit_target, kappa_lp_pix
from .theory import Theory
from .g3 import FastHistogram, fit_g3, g3_params, variance_from_cl
from .cl_transform import cl_NG_to_cl_G
from .config import THEORY_MODEL, NSIDE, GEN_LMAX, L_LP, ELLMAX, FIT_WEIGHTS


class SimModel:
    def __init__(self, ID, nz, theory_model=THEORY_MODEL, nside=NSIDE, gen_lmax=GEN_LMAX, l_lp=L_LP,
                 ellmax=ELLMAX, fit_weights=FIT_WEIGHTS):
        self.ID, self.nz = ID, nz
        self.n_bins      = len(nz)
        self.nside, self.gen_lmax, self.l_lp, self.ellmax = nside, gen_lmax, l_lp, ellmax
        self.fit_weights = fit_weights
        self.sim         = GowerStSim(ID, nz)                             # loads the shells
        self.theory      = Theory(self.sim.cosmo_params, theory_model)
        self.hist        = FastHistogram(hp.nside2npix(nside))
        self.delta       = np.zeros((self.n_bins, 2))                     # calibration shift of (a, b)

    def fit_stage(self, delta_z=None, reference=False):
        """
        Returns (kappa_lp_pix or None, cl_NG (ell <= ellmax), fitted (a, b) per bin, var per bin) at delta_z.
        kappa_lp_pix (the calibration and plot reference) is only built if reference=True.
        """
        K     = self.sim.kappa_hr(delta_z)
        fitK  = [fit_target(K[i], self.nside, self.gen_lmax) for i in range(self.n_bins)]
        lp    = np.array([kappa_lp_pix(K[i], self.nside, self.l_lp) for i in range(self.n_bins)]) if reference else None
        del K
        cl_NG = self.theory(self.nz, self.ellmax, delta_z)
        var   = np.array([variance_from_cl(cl_NG[i, i, :self.gen_lmax + 1]) for i in range(self.n_bins)])
        ab    = np.array([fit_g3(*self.hist(fitK[i]), var[i], weights=self.fit_weights)[:2] for i in range(self.n_bins)])
        return lp, cl_NG, ab, var

    def params_and_cl_G(self, cl_NG, ab, var):
        params = np.array([g3_params(ab[i], var[i]) for i in range(self.n_bins)])
        return params, cl_NG_to_cl_G(cl_NG, params)[:, :, :self.gen_lmax + 1]

    def calibrate(self, calibrator, kappa_lp, cl_NG, ab_fit, var, log=print):
        """Sets self.delta (bin by bin, Delta z = 0). Returns the objectives at the fit and after calibration."""
        f_fit, f_cal = np.zeros(self.n_bins), np.zeros(self.n_bins)
        for i in range(self.n_bins):
            ab_cal, f_fit[i], f_cal[i] = calibrator.calibrate(kappa_lp[i], cl_NG[i, i], var[i], ab_fit[i])
            self.delta[i] = ab_cal - ab_fit[i]
            log(f'[ID={self.ID:03d}] bin {i+1}: (a, b) = ({ab_fit[i][0]:.4f}, {ab_fit[i][1]:.4f}) -> '
                f'({ab_cal[0]:.4f}, {ab_cal[1]:.4f}), objective {f_fit[i]:.2e} -> {f_cal[i]:.2e}')
        return f_fit, f_cal

    def evaluate(self, delta_z):
        """(params, cl_G) at delta_z, with (a, b) = weighted fit + self.delta."""
        _, cl_NG, ab, var = self.fit_stage(delta_z)
        return self.params_and_cl_G(cl_NG, ab + self.delta, var)
