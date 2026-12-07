"""
The G3 point transformation and its fit to a kappa map.

For a standard normal field y,

    kappa = G3(y | a, b, c) = (exp(a y - a^2/2) + b y + c) / (1 + c) - 1

has <kappa> = 0 for any (a, b, c), and variance

    var(kappa) = (exp(a^2) - 1 + 2 a b + b^2) / (1 + c)^2.

Variance constraint: fixing var(kappa) to the variance predicted by the C_ell of the field leaves
(a, b) free and gives c = sqrt((exp(a^2) - 1 + 2 a b + b^2) / var) - 1.

Contents
    variance_from_cl   variance of a field from its C_ell
    G3                 the transform
    g3_params          (a, b) and var -> (a, b, c), with c from the variance constraint
    FastHistogram      kappa map -> (x, <kappa | x>), the points G3 is fitted to
    fit_g3             variance-constrained least-squares fit of (a, b) to those points
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def variance_from_cl(cl):
    """Variance of a field with power spectrum cl (cl[ell], ell = 0, 1, ...)."""
    cl  = np.asarray(cl)
    ell = np.arange(len(cl))
    return np.sum((2*ell + 1) * cl) / (4*np.pi)


def G3(y, params):
    """kappa = G3(y | a, b, c), params = (a, b, c)."""
    a, b, c = params
    return (1 / (1 + c)) * (np.exp(a*y - 0.5*a**2) + b*y + c) - 1   # this operation order = fitter.Gn, bit for bit


def g3_params(ab, var):
    """(a, b) -> (a, b, c), with c from the variance constraint var(kappa) = var."""
    a, b = ab
    return np.array([a, b, np.sqrt((np.exp(a**2) - 1 + 2*a*b + b**2) / var) - 1])


class FastHistogram:
    """
    The points G3 is fitted to (black triangles in Fig. 1 of arXiv:2411.04759): each pixel of a map
    gets the Gaussian value x = Phi^-1(rank / npix) of its rank, the x in x_range are split into
    n_bins equal bins, and each bin gives (bin centre, mean kappa of its pixels).

    Everything except the sorted map depends only on npix, so it is computed once here and the
    call is just a sort and a bincount. Same output as fitter.auxiliary_functions.histogramer2d.
    """
    def __init__(self, npix, n_bins=1000, x_range=(-10, 4.5)):
        cdf  = np.clip(np.arange(1, npix + 1) / npix, 1e-10, 1 - 1e-10)
        x    = norm.ppf(cdf)
        self.mask   = (x >= x_range[0]) & (x <= x_range[1])
        x_in        = x[self.mask]
        edges       = np.linspace(x_in.min(), x_in.max(), n_bins + 1)
        self.idx    = np.clip(np.digitize(x_in, edges) - 1, 0, n_bins - 1)
        self.n_bins = n_bins
        self.counts = np.bincount(self.idx, minlength=n_bins)
        self.keep   = self.counts > 0
        self.x      = (0.5 * (edges[1:] + edges[:-1]))[self.keep]

    def __call__(self, kappa_map):
        """Returns (x, mean kappa in each x bin)."""
        y_sum = np.bincount(self.idx, weights=np.sort(kappa_map)[self.mask], minlength=self.n_bins)
        return self.x, y_sum[self.keep] / self.counts[self.keep]


def fit_g3(x, y, var, weights='pdf', ab_init=None):
    """
    Least-squares fit of G3 to the points (x, y) from FastHistogram, with c set by the variance
    constraint, so only (a, b) are free. Returns (a, b, c).

    weights : 'pdf' weights each point by phi(x), the fraction of pixels in its (uniform in x) bin,
              so the fit is a per-pixel least squares instead of being dominated by the few pixels
              in the high-x tail. None gives every point the same weight.
    ab_init : starting (a, b) for BFGS. None starts from the best point of a 25 x 25 grid.

    The cost is divided by var: the minimum is the same, but the cost is then O(1) and BFGS
    converges (with the raw cost, O(1e-6), it stops after 0-4 iterations).
    """
    w = np.ones_like(x) if weights is None else norm.pdf(x) if weights == 'pdf' else np.asarray(weights)
    w = w / w.mean()

    def cost(ab):
        try:
            return np.sum(w * (G3(x, g3_params(ab, var)) - y)**2) / var
        except Exception:
            return np.inf

    if ab_init is None:
        a_grid = np.linspace(0.01, 1.7, 25)
        b_grid = np.linspace(0.01, 2.7, 25)
        grid   = np.array([[cost([a, b]) for a in a_grid] for b in b_grid])
        j, i   = np.unravel_index(np.argmin(grid), grid.shape)
        ab_init = np.array([a_grid[i], b_grid[j]])

    result = minimize(cost, ab_init, method='BFGS')
    return g3_params(result.x, var)
