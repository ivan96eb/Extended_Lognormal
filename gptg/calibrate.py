"""
Calibration of the G3 (a, b) of one bin, so that the low-passed mocks have the PDF of the sim.

The G3 fit (g3.fit_g3) is done on the fit target (kappa band-limited to 3 Nside - 1). But the mocks are
compared with the sim after the low-pass to 2 Nside with the pixel window (kappa_lp_pix), and a local
transform followed by that low-pass does not keep the fitted PDF (the low-passed mocks under-predict
the peak). So (a, b) are tuned until the PDF of the low-passed mocks matches kappa_lp_pix:

    objective(a, b) = mean over mocks of  mean_q (Q_mock(q) - Q_sim(q))^2 / var

with Q the quantile function at 999 probabilities q in [0.001, 0.999], c from the variance constraint,
and mocks of this bin alone (only its auto cl_G matters for its one-point PDF). The mocks use the same
N_CAL white-noise realizations at every evaluation, so the objective is a smooth function of (a, b),
minimized with Nelder-Mead from the fitted (a, b).

The white noise is drawn with hp.synalm (seed CAL_SEED), as in build_training_set_old_approach.py
(removed in ecdfe0a), so the calibration shifts stored in the training data can be reproduced.
"""
import numpy as np
import healpy as hp
from scipy.optimize import minimize
from .g3 import G3, g3_params
from .cl_transform import cl_NG_to_cl_G
from .mocks import pixwin_filter, lowpass_pixwin
from .config import NSIDE, GEN_LMAX, L_LP

N_CAL     = 3                                 # white-noise realizations per objective evaluation
CAL_SEED  = 12345
CAL_PROBS = np.linspace(0.001, 0.999, 999)    # probabilities at which the quantiles are compared
XATOL, FATOL, MAXFEV = 1e-4, 1e-8, 200        # Nelder-Mead settings


class Calibrator:
    """
        cal = Calibrator(pixwin)                                  # draws the white noise once
        ab_cal, f_fit, f_cal = cal.calibrate(kappa_lp_pix_i, cl_NG_ii, var_i, ab_fit_i)

    cl_NG_ii : auto C_ell of the bin, full ell range of the theory (the Gaussianization uses all of it)
    var_i    : variance of the bin from cl_NG_ii at ell <= gen_lmax (the variance constraint)
    """
    def __init__(self, pixwin, nside=NSIDE, gen_lmax=GEN_LMAX, l_lp=L_LP):
        self.nside, self.gen_lmax, self.l_lp = nside, gen_lmax, l_lp
        self.ell_alm, _ = hp.Alm.getlm(gen_lmax)
        self.pw_filter  = pixwin_filter(pixwin, l_lp)
        state = np.random.get_state()                  # do not disturb the caller's random state
        np.random.seed(CAL_SEED)
        self.white = [hp.synalm(np.ones(gen_lmax + 1), lmax=gen_lmax) for _ in range(N_CAL)]
        np.random.set_state(state)

    def cl_G_auto(self, params, cl_ii):
        """Gaussian C_ell of one bin (ell <= gen_lmax, ell < 2 set to 0) for G3 params and its kappa C_ell."""
        c = cl_NG_to_cl_G(cl_ii[None, None], params[None])[0, 0, :self.gen_lmax + 1]
        c[:2] = 0
        return c

    def mock(self, params, cl_ii, white):
        """One low-passed, pixel-window-convolved mock of the bin from one white-noise realization."""
        sqrt_cl = np.sqrt(np.clip(self.cl_G_auto(params, cl_ii), 0, None))[self.ell_alm]
        y = hp.alm2map(white * sqrt_cl, self.nside, lmax=self.gen_lmax)
        return lowpass_pixwin(G3(y, params), self.pw_filter, self.nside, self.l_lp)

    def objective(self, ab, cl_ii, var, q_sim):
        p = g3_params(ab, var)
        if not np.all(np.isfinite(p)) or p[0] <= 0 or p[1] < 0 or p[2] <= -1:
            return 1e10
        try:
            d = [np.mean((np.quantile(self.mock(p, cl_ii, w), CAL_PROBS) - q_sim)**2) / var for w in self.white]
            return float(np.mean(d))
        except Exception:
            return 1e10

    def calibrate(self, kappa_lp_pix_map, cl_ii, var, ab_fit):
        """Returns (a, b) calibrated, objective at ab_fit, objective at the calibrated (a, b)."""
        q_sim = np.quantile(kappa_lp_pix_map, CAL_PROBS)
        f_fit = self.objective(ab_fit, cl_ii, var, q_sim)
        res   = minimize(self.objective, ab_fit, args=(cl_ii, var, q_sim), method='Nelder-Mead',
                         options=dict(xatol=XATOL, fatol=FATOL, maxfev=MAXFEV))
        return res.x, f_fit, res.fun
