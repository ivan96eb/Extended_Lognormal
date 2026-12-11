"""
G3 + C_ell^G emulator in the (sigma^2_kappa, g_k) parameterization, Delta z = 0.

Per bin i, the G3 transform  kappa = (e^{a y - a^2/2} + b y + c)/(1 + c) - 1  is emulated through
    log sigma^2_kappa,                       sigma^2_kappa = S(a, b) / (1 + c)^2,  S = e^{a^2} - 1 + 2ab + b^2
    g_k = G3(x_k) / sigma_kappa  (k = 1..K)  = (e^{a x_k - a^2/2} + b x_k - 1) / sqrt(S(a, b))
g_k depends on (a, b) only, so (a, b) are recovered from the emulated g_k by least squares and
c = sqrt(S / sigma^2_kappa) - 1 restores the variance constraint exactly.
C_ell^G is emulated through its Cholesky factor L (upper, cl_G = L^T L, all 10 entries > 0 for ell >= 2):
PCA of log L (ell >= 2), GP per PCA coefficient; positive definite by construction.

Every scalar uses its own GP: ARD RBF kernel + polynomial basis (constant or quadratic in the cosmology,
Rasmussen & Williams 2.7 with a broad Gaussian prior on the basis coefficients) + white noise.
Hyperparameters are fitted with numpy/torch at training time; prediction is plain torch
(k_*^T alpha), differentiable, torch >= 1.12, no gpytorch needed.

Recovery of (a, b) for HMC: Levenberg-Marquardt to convergence without the graph (start from GPs of a, b),
then ONE Gauss-Newton step with the graph, which gives the implicit-function gradient d(a,b)/d(g_k).
"""
import numpy as np
import torch

DT = torch.double
N_BINS = 4
X_K_DEFAULT = (-1.0, 0.5, 2.0)


# =============================== GP ===============================

def basis_features(X, kind):
    """X: (n, d) standardized inputs (numpy or torch). 'const' -> [1], 'quad' -> [1, x, x_i x_j (i <= j)]."""
    lib = torch if torch.is_tensor(X) else np
    one = lib.ones_like(X[:, :1])
    if kind == 'const':
        return one
    d = X.shape[1]
    iu, ju = np.triu_indices(d)
    return lib.cat([one, X, X[:, iu] * X[:, ju]], 1) if lib is torch else np.c_[one, X, X[:, iu] * X[:, ju]]


class GP:
    """Scalar GP; y standardized internally. Hyperparameters: ARD lengthscales, amplitude, noise."""

    def __init__(self, basis='quad', sigma_basis=3.0, min_noise=1e-8):
        self.basis, self.sigma_basis, self.min_noise = basis, sigma_basis, min_noise

    # ---- kernel ----
    def _K(self, X1, X2, theta):
        """theta = (log ell (d), log amp, log noise), torch. Without the noise term."""
        d = X1.shape[1]
        ell, amp = torch.exp(theta[:d]), torch.exp(theta[d])
        D = ((X1[:, None, :] - X2[None, :, :]) / ell)**2
        K = amp**2 * torch.exp(-0.5 * D.sum(-1))
        P1, P2 = basis_features(X1, self.basis), basis_features(X2, self.basis)
        return K + self.sigma_basis**2 * P1 @ P2.T

    def _Kn(self, X, theta):
        noise = torch.exp(theta[-1]) + self.min_noise
        return self._K(X, X, theta) + noise * torch.eye(len(X), dtype=DT)

    def _nll(self, theta, X, y):
        Kn = self._Kn(X, theta)
        Lc = torch.linalg.cholesky(Kn)
        alpha = torch.cholesky_solve(y[:, None], Lc)[:, 0]
        return 0.5 * y @ alpha + torch.log(torch.diagonal(Lc)).sum()

    def fit(self, X, y, theta=None, n_iter=200):
        """X (n, d) standardized numpy, y (n,) numpy. If theta is given, hyperparameters are not refitted."""
        self.X = torch.tensor(X, dtype=DT)
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y))
        yt = torch.tensor((y - self.y_mean) / self.y_std, dtype=DT)
        d = X.shape[1]
        if theta is None:
            best = None
            for l0 in (0.5, 1.5, 4.0):
                th = torch.tensor(np.r_[np.full(d, np.log(l0)), 0.0, np.log(1e-3)], dtype=DT, requires_grad=True)
                opt = torch.optim.LBFGS([th], lr=0.5, max_iter=n_iter, line_search_fn='strong_wolfe')

                def closure():
                    opt.zero_grad()
                    loss = self._nll(th, self.X, yt)
                    loss.backward()
                    return loss
                try:
                    opt.step(closure)
                    with torch.no_grad():
                        val = float(self._nll(th, self.X, yt))
                except RuntimeError:          # Cholesky failure along the path
                    continue
                if np.isfinite(val) and (best is None or val < best[0]):
                    best = (val, th.detach().clone())
            theta = best[1]
        self.theta = torch.as_tensor(theta, dtype=DT).detach().clone()
        with torch.no_grad():
            Kn = self._Kn(self.X, self.theta)
            self.Kinv = torch.linalg.inv(Kn)
            self.alpha = self.Kinv @ yt
        self.yn = yt.numpy()
        return self

    def predict(self, Xs):
        """Xs: (m, d) torch (standardized). Differentiable. Returns (m,)."""
        return self._K(Xs, self.X, self.theta) @ self.alpha * self.y_std + self.y_mean

    def loo(self, y=None):
        """Exact leave-one-out predictions (fixed hyperparameters). y: other targets with the same inputs
        (e.g. a refitted PCA coefficient); standardized with this GP's mean/std."""
        Kinv = self.Kinv.numpy()
        yn = self.yn if y is None else (y - self.y_mean) / self.y_std
        return (yn - (Kinv @ yn) / np.diag(Kinv)) * self.y_std + self.y_mean

    def state(self):
        return dict(X=self.X.numpy(), theta=self.theta.numpy(), alpha=self.alpha.numpy(),
                    y_mean=self.y_mean, y_std=self.y_std, basis=self.basis, sigma_basis=self.sigma_basis,
                    min_noise=self.min_noise)

    @classmethod
    def from_state(cls, s):
        g = cls(str(s['basis']), float(s['sigma_basis']), float(s['min_noise']))
        g.X, g.theta, g.alpha = (torch.tensor(np.asarray(s[k]), dtype=DT) for k in ('X', 'theta', 'alpha'))
        g.y_mean, g.y_std = float(s['y_mean']), float(s['y_std'])
        return g


# =============================== G3 helpers ===============================

def S_of(a, b):
    lib = torch if torch.is_tensor(a) else np
    return lib.exp(a**2) - 1 + 2 * a * b + b**2


def g_std(x, a, b):
    """G3(x) / sigma_kappa; x (K,), a, b (...,) -> (..., K). numpy or torch."""
    lib = torch if torch.is_tensor(a) else np
    a_, b_ = a[..., None], b[..., None]
    return (lib.exp(a_ * x - a_**2 / 2) + b_ * x - 1) / lib.sqrt(S_of(a_, b_))


def g_std_jac(x, a, b):
    """d g_std / d(a, b): (..., K, 2), torch."""
    a_, b_ = a[..., None], b[..., None]
    E = torch.exp(a_ * x - a_**2 / 2)
    h = E + b_ * x - 1
    S = S_of(a_, b_)
    dS_da = 2 * a_ * torch.exp(a_**2) + 2 * b_
    dS_db = 2 * a_ + 2 * b_
    dga = E * (x - a_) / torch.sqrt(S) - h * dS_da / (2 * S**1.5)
    dgb = x / torch.sqrt(S) - h * dS_db / (2 * S**1.5)
    return torch.stack([dga, dgb], -1)


def c_of(a, b, sig2):
    lib = torch if torch.is_tensor(a) else np
    return lib.sqrt(S_of(a, b) / sig2) - 1


def recover_ab(g, x, ab0, n_iter=100, tol=1e-13):
    """Least-squares (a, b) from g = g_std(x, a, b) + error. g (..., K) torch, ab0 (..., 2) start.
    LM without the graph, then one Gauss-Newton step with the graph (implicit-function gradient wrt g)."""
    x = torch.as_tensor(x, dtype=DT)
    with torch.no_grad():
        th = ab0.detach().clone()
        gd = g.detach()
        lam = torch.full(th.shape[:-1], 1e-3, dtype=DT)
        r = g_std(x, th[..., 0], th[..., 1]) - gd
        cost = (r**2).sum(-1)
        for _ in range(n_iter):
            J = g_std_jac(x, th[..., 0], th[..., 1])
            JtJ = J.transpose(-1, -2) @ J
            A = JtJ + lam[..., None, None] * torch.diag_embed(torch.diagonal(JtJ, dim1=-2, dim2=-1))
            step = torch.linalg.solve(A, (J.transpose(-1, -2) @ r[..., None]))[..., 0]
            th_new = th - step
            r_new = g_std(x, th_new[..., 0], th_new[..., 1]) - gd
            cost_new = (r_new**2).sum(-1)
            ok = torch.isfinite(cost_new) & (cost_new <= cost)
            th = torch.where(ok[..., None], th_new, th)
            r = torch.where(ok[..., None], r_new, r)
            dcost = torch.where(ok, cost - cost_new, torch.zeros_like(cost))
            cost = torch.where(ok, cost_new, cost)
            lam = torch.where(ok, lam / 3, lam * 4)
            if torch.all(dcost <= tol * (1 + cost)) and torch.all(step.abs().max(-1).values < 1e-10):
                break
    # one Gauss-Newton step carrying the graph of g
    J = g_std_jac(x, th[..., 0], th[..., 1])
    r = g_std(x, th[..., 0], th[..., 1]) - g
    JtJ = J.transpose(-1, -2) @ J
    return th - torch.linalg.solve(JtJ, J.transpose(-1, -2) @ r[..., None])[..., 0]


# =============================== C_ell^G through L ===============================

IU = np.triu_indices(N_BINS)      # (i <= j): the 10 nonzero entries of the upper Cholesky factor


def L_to_feat(L):
    """L (n, 4, 4, n_ell) -> log of the 10 upper entries at ell >= 2: (n, 10 * (n_ell - 2))."""
    return np.log(L[:, IU[0], IU[1], 2:]).reshape(len(L), -1)


def feat_to_L(f, n_ell):
    """inverse of L_to_feat; torch (m, 10 * (n_ell - 2)) -> (m, 4, 4, n_ell); ell = 0, 1 as the training set."""
    m = f.shape[0]
    vals = torch.exp(f).reshape(m, len(IU[0]), n_ell - 2)
    L = torch.zeros((m, N_BINS, N_BINS, n_ell), dtype=DT)
    L[:, IU[0], IU[1], 2:] = vals
    L[:, range(N_BINS), range(N_BINS), :2] = 1e-10
    return L


def cl_from_L(L):
    lib = torch if torch.is_tensor(L) else np
    return lib.einsum('...kil,...kjl->...ijl', L, L)


# =============================== emulator ===============================

class G3Emulator:
    """
    Train:   emu = G3Emulator(cosmo, params, L, n_pca=8).fit()
    Predict: params, L = emu.predict(torch.tensor(cosmo_6))     # (4, 3), (4, 4, n_ell); differentiable
    Save:    emu.save(path);  G3Emulator.load(path)
    """

    def __init__(self, cosmo, params, L, n_pca=8, x_k=X_K_DEFAULT, basis='quad', basis_cl=None):
        self.cosmo, self.params, self.L = np.asarray(cosmo), np.asarray(params), np.asarray(L)
        self.n_pca, self.x_k = n_pca, np.asarray(x_k, float)
        self.basis, self.basis_cl = basis, basis_cl or basis
        self.n_ell = self.L.shape[-1]
        self.x_mean, self.x_std = self.cosmo.mean(0), self.cosmo.std(0)
        self.t_x_k = torch.tensor(self.x_k, dtype=DT)

    # ---- training targets ----
    def targets(self, params=None):
        p = self.params if params is None else params
        a, b, c = p[..., 0], p[..., 1], p[..., 2]
        log_sig2 = np.log(S_of(a, b) / (1 + c)**2)                   # (n, 4)
        gk = g_std(self.x_k, a, b)                                   # (n, 4, K)
        return log_sig2, gk

    def Xn(self, cosmo):
        return (cosmo - self.x_mean) / self.x_std

    def fit(self, verbose=True):
        X = self.Xn(self.cosmo)
        log_sig2, gk = self.targets()
        nb, K = gk.shape[1], gk.shape[2]
        mk = lambda y, basis=self.basis: GP(basis).fit(X, y)
        self.gp_sig2 = [mk(log_sig2[:, i]) for i in range(nb)]
        self.gp_g = [[mk(gk[:, i, k]) for k in range(K)] for i in range(nb)]
        self.gp_ab0 = [[mk(self.params[:, i, j]) for j in range(2)] for i in range(nb)]   # LM start only
        F = L_to_feat(self.L)
        self.f_mean = F.mean(0)
        U, s, Vt = np.linalg.svd(F - self.f_mean, full_matrices=False)
        self.f_comp = Vt[:self.n_pca]
        coef = (F - self.f_mean) @ self.f_comp.T
        self.gp_cl = [mk(coef[:, q], self.basis_cl) for q in range(self.n_pca)]
        if verbose:
            ev = s**2 / (s**2).sum()
            print(f'G3Emulator: {len(X)} cosmologies, PCA {self.n_pca} (unexplained variance of log L: '
                  f'{1 - ev[:self.n_pca].sum():.2e}), basis {self.basis}/{self.basis_cl}')
        self._to_torch()
        return self

    def _to_torch(self):
        self.t_x_mean, self.t_x_std = torch.tensor(self.x_mean, dtype=DT), torch.tensor(self.x_std, dtype=DT)
        self.t_f_mean, self.t_f_comp = torch.tensor(self.f_mean, dtype=DT), torch.tensor(self.f_comp, dtype=DT)
        self.t_x_k = torch.tensor(self.x_k, dtype=DT)

    # ---- prediction (torch, differentiable) ----
    def predict_parts(self, cosmo):
        """cosmo (6,) or (m, 6) torch -> dict of emulated variables (m, ...)."""
        c = cosmo if cosmo.dim() == 2 else cosmo[None]
        Xs = (c - self.t_x_mean) / self.t_x_std
        sig2 = torch.exp(torch.stack([g.predict(Xs) for g in self.gp_sig2], -1))                       # (m, 4)
        gk = torch.stack([torch.stack([g.predict(Xs) for g in row], -1) for row in self.gp_g], 1)    # (m, 4, K)
        ab0 = torch.stack([torch.stack([g.predict(Xs) for g in row], -1) for row in self.gp_ab0], 1)  # (m, 4, 2)
        coef = torch.stack([g.predict(Xs) for g in self.gp_cl], -1)                                    # (m, n_pca)
        return dict(sig2=sig2, gk=gk, ab0=ab0, coef=coef)

    def params_from(self, sig2, gk, ab0):
        ab = recover_ab(gk, self.t_x_k, ab0)
        a, b = ab[..., 0], ab[..., 1]
        return torch.stack([a, b, c_of(a, b, sig2)], -1)

    def L_from(self, coef):
        return feat_to_L(self.t_f_mean + coef @ self.t_f_comp, self.n_ell)

    def predict(self, cosmo):
        """-> params (4, 3) [or (m, 4, 3)], L (4, 4, n_ell) [or (m, ...)]; cl_G = cl_from_L(L)."""
        d = self.predict_parts(cosmo)
        p, L = self.params_from(d['sig2'], d['gk'], d['ab0']), self.L_from(d['coef'])
        return (p[0], L[0]) if cosmo.dim() == 1 else (p, L)

    # ---- exact leave-one-out (hyperparameters fixed; PCA basis refitted without the left-out cosmology) ----
    def loo(self):
        """Returns params_loo (n, 4, 3), L_loo (n, 4, 4, n_ell) as numpy."""
        n = len(self.cosmo)
        log_sig2, gk = self.targets()
        sig2 = np.exp(np.stack([g.loo(log_sig2[:, i]) for i, g in enumerate(self.gp_sig2)], -1))
        gkl = np.stack([np.stack([g.loo(gk[:, i, k]) for k, g in enumerate(row)], -1) for i, row in enumerate(self.gp_g)], 1)
        ab0 = np.stack([np.stack([g.loo(self.params[:, i, j]) for j, g in enumerate(row)], -1) for i, row in enumerate(self.gp_ab0)], 1)
        with torch.no_grad():
            P = self.params_from(torch.tensor(sig2, dtype=DT), torch.tensor(gkl, dtype=DT), torch.tensor(ab0, dtype=DT)).numpy()
        F = L_to_feat(self.L)
        Kinvs = [g.Kinv.numpy() for g in self.gp_cl]
        L_loo = np.zeros_like(self.L)
        for m in range(n):
            keep = np.arange(n) != m
            fm = F[keep].mean(0)
            Vt = np.linalg.svd(F[keep] - fm, full_matrices=False)[2][:self.n_pca]
            coef = (F - fm) @ Vt.T                            # row m is not used by the LOO formula
            pred = np.zeros(self.n_pca)
            for q, Kinv in enumerate(Kinvs):
                y = coef[:, q]
                mu, sd = y[keep].mean(), y[keep].std()
                yn = (y - mu) / sd
                yn[m] = 0.0                                   # irrelevant for the exact LOO formula
                pred[q] = (yn[m] - (Kinv[m] @ yn) / Kinv[m, m]) * sd + mu
            with torch.no_grad():
                L_loo[m] = feat_to_L(torch.tensor(fm + pred @ Vt, dtype=DT)[None], self.n_ell)[0].numpy()
        return P, L_loo

    # ---- persistence ----
    def save(self, path):
        out = dict(x_mean=self.x_mean, x_std=self.x_std, x_k=self.x_k, n_pca=self.n_pca, n_ell=self.n_ell,
                   f_mean=self.f_mean, f_comp=self.f_comp)
        groups = dict(sig2=[self.gp_sig2], g=self.gp_g, ab0=self.gp_ab0, cl=[self.gp_cl])
        for name, rows in groups.items():
            for i, row in enumerate(rows):
                for k, gp in enumerate(row):
                    for key, val in gp.state().items():
                        out[f'{name}_{i}_{k}_{key}'] = val
        np.savez(path, **out)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        e = cls.__new__(cls)
        e.x_mean, e.x_std, e.x_k, e.f_mean, e.f_comp = d['x_mean'], d['x_std'], d['x_k'], d['f_mean'], d['f_comp']
        e.n_pca, e.n_ell = int(d['n_pca']), int(d['n_ell'])

        def gp(name, i, k):
            pre = f'{name}_{i}_{k}_'
            return GP.from_state({key[len(pre):]: d[key] for key in d.files if key.startswith(pre)})
        K = len(e.x_k)
        e.gp_sig2 = [gp('sig2', 0, i) for i in range(N_BINS)]
        e.gp_g = [[gp('g', i, k) for k in range(K)] for i in range(N_BINS)]
        e.gp_ab0 = [[gp('ab0', i, j) for j in range(2)] for i in range(N_BINS)]
        e.gp_cl = [gp('cl', 0, q) for q in range(e.n_pca)]
        e._to_torch()
        return e
