import numpy as np 
import pyccl as ccl
import torch 
from .delta_z_shifter import shift_nz_all
from .debiaser import ccl_biaser
from .GowerSt_map_maker import GowerStConvergenceIA_Deltaz
from .auxiliary_functions import histogramer2d
from .fitter import fit_gn_with_constraint
from .transform_cls import C_NG_to_C_G
from .transforms import degrade_karmmalike

def cl_ccl(nz,ID,ellmax,Deltaz=None,bias=None):
    """
    Computes the kappa cls auto and cross at a given cosmology and deltazs
    
    Parameters
    ----------
    nz : array
        List of tomographic distributions [np.array([z,nz_1]),...,np.array([z,nz_Nbins])]
    ID : int
        Simulation ID
    ellmax : int
        ellmax for the cls computation
    Deltaz : array
        Array of shifts of nz distributions. Defaults to None (no shifts)
    
    Returns
    -------
    cl_kappa : array
        kappa powerspectrum at Omega and Deltaz with ellmax ell-modes of shape (Nbins,Nbins,ellmax+1)
    """    
    cosmopath = '/spiff/ssarnabo/GowerStSims/IvanData/GowerStCosmoPars.npy'
    cosmo     = np.load(cosmopath)[ID-1]
    N_bins    = len(nz) # We compute the number of bins according to the nzs
    if Deltaz is None:
        Deltaz = np.zeros(N_bins)
    assert N_bins == len(Deltaz), "Number of Deltaz's should be equal to number of n(z)" 
    # We shift the distributions (if Deltaz \neq 0)
    if np.all(np.array(Deltaz) == 0):
        n_z = nz
    else:
        n_z = shift_nz_all(nz, Deltaz)
    # We define the cls and the array of ells
    cl      = np.zeros((N_bins,N_bins,ellmax+1)) 
    ell     = np.arange(ellmax+1)
    # Retrieve the cosmology to pass it to ccl
    Omega_m = cosmo[0]
    sigma_8 = cosmo[1] 
    w       = cosmo[2]
    h       = cosmo[4]
    Omega_b = cosmo[3] / h / h
    ns      = cosmo[5]
    mnu     = cosmo[6]
    cosmology = ccl.Cosmology(Omega_c=Omega_m-Omega_b, Omega_b=Omega_b,
                    h=h, n_s=ns, sigma8=sigma_8,w0=w,m_nu=mnu)
    # We compute auto and cross powerspectra
    for i in range(N_bins):
        for j in range(i+1):
            tracer_i = ccl.WeakLensingTracer(cosmology, dndz=(n_z[i][0], n_z[i][1]))
            tracer_j = ccl.WeakLensingTracer(cosmology, dndz=(n_z[j][0], n_z[j][1]))
            cl_ij    = ccl.angular_cl(cosmology, tracer_i, tracer_j, ell,
                                      limber_integration_method='spline')
            cl[i,j]  = cl_ij  
            cl[j,i]  = cl_ij
    if bias is not None:
        return ccl_biaser(cl.reshape(1,N_bins,N_bins,ellmax+1),bias)[0] 
    else:
        return cl

def compute_cl_G_and_params(ID,nz,bias_correction,ellmax,Nside,N,Deltaz=None):
    N_bins   = len(nz)
    cl       = cl_ccl(nz,ID,ellmax,Deltaz,bias=bias_correction)
    kappa_hr = GowerStConvergenceIA_Deltaz(ID,nz,Deltaz).get_kappa_map()
    kappa    = np.array([degrade_karmmalike(torch.tensor(kappa_hr[k])) for k in range(N_bins)]) 
    fitted_params  = np.zeros((N_bins,int(N)))
    for i in range(N_bins):
        _,x,y            = histogramer2d(kappa[i],1000,(-10,4.5))
        fitted_params[i] = fit_gn_with_constraint(x,y,N,cl[i,i,:3*Nside])
    cl_G = C_NG_to_C_G(cl, fitted_params, N_bins, N)
    cl_G = cl_G[:,:,:3*Nside]
    return fitted_params,cl_G

def cl_ccl_pm_epsilon(nz,ID,ellmax,epsilon=1e-6,bias=None):
    N_bins     = len(nz) 
    cl_plus_e  = []
    cl_minus_e = []
    for i in range(N_bins):
        Deltaz    = np.zeros(N_bins)
        Deltaz[i] = epsilon 
        cl_plus_e.append(cl_ccl(nz,ID,ellmax,Deltaz,bias))
        Deltaz    = np.zeros(N_bins)
        Deltaz[i] = -epsilon 
        cl_minus_e.append(cl_ccl(nz,ID,ellmax,Deltaz,bias))
    cl_plus_e  = np.array(cl_plus_e)
    cl_minus_e = np.array(cl_minus_e)
    return cl_minus_e,cl_plus_e

from concurrent.futures import ProcessPoolExecutor

def _generate_kappa(nz, ID, Deltaz):
    kappa_hr = GowerStConvergenceIA_Deltaz(ID, nz, Deltaz).get_kappa_map()
    kappa = np.array([degrade_karmmalike(torch.tensor(kappa_hr[k])) for k in range(len(nz))])
    return kappa

def kappa_pm_epsilon(nz, ID, epsilon=1e-6):
    N_bins = len(nz)
    tasks = []
    for i in range(N_bins):
        Deltaz_p = np.zeros(N_bins)
        Deltaz_p[i] = epsilon
        Deltaz_m = np.zeros(N_bins)
        Deltaz_m[i] = -epsilon
        tasks.append(Deltaz_m)
        tasks.append(Deltaz_p)
    
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(_generate_kappa, nz, ID, dz) for dz in tasks]
        results = [f.result() for f in futures]
    
    kappa_minus_e = np.array([results[2*i] for i in range(N_bins)])
    kappa_plus_e  = np.array([results[2*i+1] for i in range(N_bins)])
    return kappa_minus_e, kappa_plus_e


class grad_params_cl_G:
    def __init__(self,nz,ID,ellmax,N,epsilon=1e-6,Nside=256,bias=None):
        self.N_bins      = len(nz)
        self.nz          = nz
        self.ID          = ID
        self.cl_mpeps    = cl_ccl_pm_epsilon(nz,ID,ellmax,epsilon=epsilon,bias=bias) 
        self.N           = N
        self.Nside       = Nside
        self.epsilon     = epsilon 
    def compute_grad(self):
        cl_G_m, cl_G_p, fitted_params_m, fitted_params_p = self._compute_all()
        grad_cl_G = 0.5 * (cl_G_p - cl_G_m) / self.epsilon
        grad_params = 0.5 * (fitted_params_p - fitted_params_m) / self.epsilon
        return grad_params, grad_cl_G

    def _compute_all(self):
        kappa_mpeps = kappa_pm_epsilon(self.nz, self.ID, self.epsilon)
        fitted_params_m = np.zeros((self.N_bins, self.N_bins, int(self.N)))
        fitted_params_p = np.zeros((self.N_bins, self.N_bins, int(self.N)))
        for k in range(self.N_bins):
            for i in range(self.N_bins):
                _, x, y = histogramer2d(kappa_mpeps[0][k, i], 1000, (-10, 4.5))
                fitted_params_m[k, i] = fit_gn_with_constraint(x, y, self.N, self.cl_mpeps[0][k, i, i, :3*self.Nside])
                _, x, y = histogramer2d(kappa_mpeps[1][k, i], 1000, (-10, 4.5))
                fitted_params_p[k, i] = fit_gn_with_constraint(x, y, self.N, self.cl_mpeps[1][k, i, i, :3*self.Nside])
        cl_G_m = np.zeros((self.N_bins, self.N_bins, self.N_bins, 3*self.Nside))
        cl_G_p = np.zeros_like(cl_G_m)
        for i in range(self.N_bins):
            cl_G_m[i] = C_NG_to_C_G(self.cl_mpeps[0][i], fitted_params_m[i], self.N_bins, self.N)[:, :, :3*self.Nside]
            cl_G_p[i] = C_NG_to_C_G(self.cl_mpeps[1][i], fitted_params_p[i], self.N_bins, self.N)[:, :, :3*self.Nside]
        return cl_G_m, cl_G_p, fitted_params_m, fitted_params_p
    

class cl_G_params_deltaz_taylor_secondorder:
    def __init__(self, nz, ID, ellmax, N, epsilon=1e-6, epsilon_hess=1e-4, Nside=256, bias=None):
        N_bins = len(nz)
        # Fiducial
        self.params_fid, self.cl_G_fid = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N)
        # Gradient (existing)
        grad = grad_params_cl_G(nz, ID, ellmax, N, epsilon, Nside, bias)
        self.grad_params, self.grad_cl_G = grad.compute_grad()
        # Hessian h00: perturb Delta z_1 with epsilon_hess
        Dz_p = np.zeros(N_bins); Dz_p[0] = epsilon_hess
        Dz_m = np.zeros(N_bins); Dz_m[0] = -epsilon_hess
        params_p, cl_G_p = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_p)
        params_m, cl_G_m = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_m)
        self.hess_cl_G_00 = (cl_G_p + cl_G_m - 2 * self.cl_G_fid) / epsilon_hess**2
        self.hess_params_00 = (params_p + params_m - 2 * self.params_fid) / epsilon_hess**2

    def cl_G(self, Deltaz):
        return (self.cl_G_fid 
                + np.einsum('kijl,k->ijl', self.grad_cl_G, Deltaz)
                + 0.5 * Deltaz[0]**2 * self.hess_cl_G_00)

    def params(self, Deltaz):
        return (self.params_fid 
                + np.einsum('kjl,k->jl', self.grad_params, Deltaz)
                + 0.5 * Deltaz[0]**2 * self.hess_params_00)
class cl_G_params_deltaz_taylor_secondorder_cross:
    """
    Direct Taylor expansion of cl_G(Δz) in Δz, including:
      - linear gradient in all 4 directions
      - h00: ∂²cl_G/∂Δz_0²
      - h11: ∂²cl_G/∂Δz_1²
      - h10: ∂²cl_G/∂Δz_0∂Δz_1

    Same expansion order as L_params_deltaz_second_order_taylor_cross,
    but applied directly to cl_G instead of going through Cholesky.

    No positive-definiteness guarantee — that's the trade-off.
    """

    def __init__(self, nz, ID, ellmax, N,
                 epsilon=1e-6, epsilon_hess=1e-4, Nside=256, bias=None):
        N_bins = len(nz)
        self.N_bins = N_bins

        # === Fiducial ===
        self.params_fid, self.cl_G_fid = compute_cl_G_and_params(
            ID, nz, bias, ellmax, Nside, N
        )

        # === Linear gradient (all directions) ===
        grad = grad_params_cl_G(nz, ID, ellmax, N, epsilon, Nside, bias)
        self.grad_params, self.grad_cl_G = grad.compute_grad()

        eh = epsilon_hess

        # === Hessian h00: perturb Δz_0 ===
        Dz_p0 = np.zeros(N_bins); Dz_p0[0] = eh
        Dz_m0 = np.zeros(N_bins); Dz_m0[0] = -eh
        params_p0, cl_G_p0 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_p0)
        params_m0, cl_G_m0 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_m0)
        self.hess_cl_G_00 = (cl_G_p0 + cl_G_m0 - 2 * self.cl_G_fid) / eh**2
        self.hess_params_00 = (params_p0 + params_m0 - 2 * self.params_fid) / eh**2

        # === Hessian h11: perturb Δz_1 ===
        Dz_p1 = np.zeros(N_bins); Dz_p1[1] = eh
        Dz_m1 = np.zeros(N_bins); Dz_m1[1] = -eh
        params_p1, cl_G_p1 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_p1)
        params_m1, cl_G_m1 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_m1)
        self.hess_cl_G_11 = (cl_G_p1 + cl_G_m1 - 2 * self.cl_G_fid) / eh**2
        self.hess_params_11 = (params_p1 + params_m1 - 2 * self.params_fid) / eh**2

        # === Cross-Hessian h10: 4-point stencil in (Δz_0, Δz_1) ===
        Dz_pp = np.zeros(N_bins); Dz_pp[0] = eh; Dz_pp[1] = eh
        Dz_pm = np.zeros(N_bins); Dz_pm[0] = eh; Dz_pm[1] = -eh
        Dz_mp = np.zeros(N_bins); Dz_mp[0] = -eh; Dz_mp[1] = eh
        Dz_mm = np.zeros(N_bins); Dz_mm[0] = -eh; Dz_mm[1] = -eh
        params_pp, cl_G_pp = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_pp)
        params_pm, cl_G_pm = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_pm)
        params_mp, cl_G_mp = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_mp)
        params_mm, cl_G_mm = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_mm)
        self.hess_cl_G_10 = (cl_G_pp - cl_G_pm - cl_G_mp + cl_G_mm) / (4 * eh**2)
        self.hess_params_10 = (params_pp - params_pm - params_mp + params_mm) / (4 * eh**2)

    def cl_G(self, Deltaz):
        return (self.cl_G_fid
                + np.einsum('kijl,k->ijl', self.grad_cl_G, Deltaz)
                + 0.5 * Deltaz[0]**2 * self.hess_cl_G_00
                + 0.5 * Deltaz[1]**2 * self.hess_cl_G_11
                + Deltaz[0] * Deltaz[1] * self.hess_cl_G_10)

    def params(self, Deltaz):
        return (self.params_fid
                + np.einsum('kjl,k->jl', self.grad_params, Deltaz)
                + 0.5 * Deltaz[0]**2 * self.hess_params_00
                + 0.5 * Deltaz[1]**2 * self.hess_params_11
                + Deltaz[0] * Deltaz[1] * self.hess_params_10)

class grad_params_L:
    def __init__(self, nz, ID, ellmax, N, epsilon=1e-6, Nside=256, bias=None):
        self.N_bins = len(nz)
        self.nz = nz
        self.ID = ID
        self.cl_mpeps = cl_ccl_pm_epsilon(nz, ID, ellmax, epsilon=epsilon, bias=bias)
        self.N = N
        self.Nside = Nside
        self.epsilon = epsilon

    def compute_grad(self):
        cl_G_m, cl_G_p, fitted_params_m, fitted_params_p = self._compute_all()
        L_m = np.zeros_like(cl_G_m)
        L_p = np.zeros_like(cl_G_p)
        for k in range(self.N_bins):
            L_m[k] = np.linalg.cholesky(cl_G_m[k].T).T
            L_p[k] = np.linalg.cholesky(cl_G_p[k].T).T
        # Off-diagonal: regular gradient
        grad_L = 0.5 * (L_p - L_m) / self.epsilon
        # Diagonal: gradient of sqrt(L_ii)
        diag_idx = np.arange(self.N_bins)
        grad_sqrt_L_diag = 0.5 * (np.sqrt(L_p[:, diag_idx, diag_idx])
                                 - np.sqrt(L_m[:, diag_idx, diag_idx])) / self.epsilon
        grad_params = 0.5 * (fitted_params_p - fitted_params_m) / self.epsilon
        return grad_params, grad_L, grad_sqrt_L_diag

    def _compute_all(self):
        kappa_mpeps = kappa_pm_epsilon(self.nz, self.ID, self.epsilon)
        fitted_params_m = np.zeros((self.N_bins, self.N_bins, int(self.N)))
        fitted_params_p = np.zeros((self.N_bins, self.N_bins, int(self.N)))
        for k in range(self.N_bins):
            for i in range(self.N_bins):
                _, x, y = histogramer2d(kappa_mpeps[0][k, i], 1000, (-10, 4.5))
                fitted_params_m[k, i] = fit_gn_with_constraint(x, y, self.N, self.cl_mpeps[0][k, i, i, :3*self.Nside])
                _, x, y = histogramer2d(kappa_mpeps[1][k, i], 1000, (-10, 4.5))
                fitted_params_p[k, i] = fit_gn_with_constraint(x, y, self.N, self.cl_mpeps[1][k, i, i, :3*self.Nside])
        cl_G_m = np.zeros((self.N_bins, self.N_bins, self.N_bins, 3*self.Nside))
        cl_G_p = np.zeros_like(cl_G_m)
        for i in range(self.N_bins):
            cl_G_m[i] = C_NG_to_C_G(self.cl_mpeps[0][i], fitted_params_m[i], self.N_bins, self.N)[:, :, :3*self.Nside]
            cl_G_p[i] = C_NG_to_C_G(self.cl_mpeps[1][i], fitted_params_p[i], self.N_bins, self.N)[:, :, :3*self.Nside]
        return cl_G_m, cl_G_p, fitted_params_m, fitted_params_p

class L_params_deltaz_first_order_taylor:
    def __init__(self, nz, ID, ellmax, N, epsilon=1e-6, Nside=256, bias=None):
        self.N_bins = len(nz)
        self.params_fid, cl_G_fid = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N)
        self.L_fid = np.linalg.cholesky(cl_G_fid.T).T
        diag_idx = np.arange(self.N_bins)
        self.sqrt_L_diag_fid = np.sqrt(self.L_fid[diag_idx, diag_idx])

        # Gradient
        grad = grad_params_L(nz, ID, ellmax, N, epsilon, Nside, bias)
        self.grad_params, self.grad_L, self.grad_sqrt_L_diag = grad.compute_grad()

    def L(self, Deltaz):
        L = self.L_fid.copy()
        # Off-diagonal: regular Taylor 
        L += np.einsum('kijl,k->ijl', self.grad_L, Deltaz)
        # Diagonal: sqrt Taylor , then square
        diag_idx = np.arange(self.N_bins)
        sqrt_diag = (self.sqrt_L_diag_fid 
                    + np.einsum('kil,k->il', self.grad_sqrt_L_diag, Deltaz))
        L[diag_idx, diag_idx] = sqrt_diag**2
        return L

    def cl_G(self, Deltaz):
        L = self.L(Deltaz)
        return np.einsum('kil,kjl->ijl', L, L)

    def params(self, Deltaz):
        return (self.params_fid
                + np.einsum('kjl,k->jl', self.grad_params, Deltaz))
    
class L_params_deltaz_second_order_taylor_delta1sqr:
    def __init__(self, nz, ID, ellmax, N, epsilon=1e-6, epsilon_hess=1e-4, Nside=256, bias=None):
        self.N_bins = len(nz)
        self.params_fid, cl_G_fid = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N)
        self.L_fid = np.linalg.cholesky(cl_G_fid.T).T
        diag_idx = np.arange(self.N_bins)
        self.sqrt_L_diag_fid = np.sqrt(self.L_fid[diag_idx, diag_idx])

        # Gradient
        grad = grad_params_L(nz, ID, ellmax, N, epsilon, Nside, bias)
        self.grad_params, self.grad_L, self.grad_sqrt_L_diag = grad.compute_grad()

        # Hessian h00: perturb Delta z_1
        eh = epsilon_hess
        Dz_p0 = np.zeros(self.N_bins); Dz_p0[0] = eh
        Dz_m0 = np.zeros(self.N_bins); Dz_m0[0] = -eh
        params_p0, cl_G_p0 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_p0)
        params_m0, cl_G_m0 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_m0)
        L_p0 = np.linalg.cholesky(cl_G_p0.T).T
        L_m0 = np.linalg.cholesky(cl_G_m0.T).T
        self.hess_L_00 = (L_p0 + L_m0 - 2 * self.L_fid) / eh**2
        self.hess_sqrt_L_diag_00 = (np.sqrt(L_p0[diag_idx, diag_idx])
                                   + np.sqrt(L_m0[diag_idx, diag_idx])
                                   - 2 * self.sqrt_L_diag_fid) / eh**2
        self.hess_params_00 = (params_p0 + params_m0 - 2 * self.params_fid) / eh**2

    def L(self, Deltaz):
        L = self.L_fid.copy()
        # Off-diagonal: regular Taylor + h00 + h11 + h10
        L += np.einsum('kijl,k->ijl', self.grad_L, Deltaz)
        L += 0.5 * Deltaz[0]**2 * self.hess_L_00
        # Diagonal: sqrt Taylor + h00 
        diag_idx = np.arange(self.N_bins)
        sqrt_diag = (self.sqrt_L_diag_fid 
                    + np.einsum('kil,k->il', self.grad_sqrt_L_diag, Deltaz)
                    + 0.5 * Deltaz[0]**2 * self.hess_sqrt_L_diag_00)
        L[diag_idx, diag_idx] = sqrt_diag**2
        return L

    def cl_G(self, Deltaz):
        L = self.L(Deltaz)
        return np.einsum('kil,kjl->ijl', L, L)

    def params(self, Deltaz):
        return (self.params_fid
                + np.einsum('kjl,k->jl', self.grad_params, Deltaz)
                + 0.5 * Deltaz[0]**2 * self.hess_params_00)
       
class L_params_deltaz_second_order_taylor_delta2sqr:
    def __init__(self, nz, ID, ellmax, N, epsilon=1e-6, epsilon_hess=1e-4, Nside=256, bias=None):
        self.N_bins = len(nz)
        self.params_fid, cl_G_fid = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N)
        self.L_fid = np.linalg.cholesky(cl_G_fid.T).T
        diag_idx = np.arange(self.N_bins)
        self.sqrt_L_diag_fid = np.sqrt(self.L_fid[diag_idx, diag_idx])

        # Gradient
        grad = grad_params_L(nz, ID, ellmax, N, epsilon, Nside, bias)
        self.grad_params, self.grad_L, self.grad_sqrt_L_diag = grad.compute_grad()

        eh = epsilon_hess

        # Hessian h11: perturb Delta z_2
        Dz_p1 = np.zeros(self.N_bins); Dz_p1[1] = eh
        Dz_m1 = np.zeros(self.N_bins); Dz_m1[1] = -eh
        params_p1, cl_G_p1 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_p1)
        params_m1, cl_G_m1 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_m1)
        L_p1 = np.linalg.cholesky(cl_G_p1.T).T
        L_m1 = np.linalg.cholesky(cl_G_m1.T).T
        self.hess_L_11 = (L_p1 + L_m1 - 2 * self.L_fid) / eh**2
        self.hess_sqrt_L_diag_11 = (np.sqrt(L_p1[diag_idx, diag_idx])
                                   + np.sqrt(L_m1[diag_idx, diag_idx])
                                   - 2 * self.sqrt_L_diag_fid) / eh**2
        self.hess_params_11 = (params_p1 + params_m1 - 2 * self.params_fid) / eh**2

    def L(self, Deltaz):
        L = self.L_fid.copy()
        # Off-diagonal: regular Taylor + h00 + h11 + h10
        L += np.einsum('kijl,k->ijl', self.grad_L, Deltaz)
        L += 0.5 * Deltaz[1]**2 * self.hess_L_11
        # Diagonal: sqrt Taylor + h00 + h11 + h10, then square
        diag_idx = np.arange(self.N_bins)
        sqrt_diag = (self.sqrt_L_diag_fid 
                    + np.einsum('kil,k->il', self.grad_sqrt_L_diag, Deltaz)
                    + 0.5 * Deltaz[1]**2 * self.hess_sqrt_L_diag_11)
        L[diag_idx, diag_idx] = sqrt_diag**2
        return L

    def cl_G(self, Deltaz):
        L = self.L(Deltaz)
        return np.einsum('kil,kjl->ijl', L, L)

    def params(self, Deltaz):
        return (self.params_fid
                + np.einsum('kjl,k->jl', self.grad_params, Deltaz)
                + 0.5 * Deltaz[1]**2 * self.hess_params_11)

class L_params_deltaz_second_order_taylor_no_cross:
    """
    Taylor expansion of L(Δz) and params(Δz) around Δz=0, including:
      - linear gradient in all 4 directions
      - h_00: ∂²/∂Δz_0²
      - h_11: ∂²/∂Δz_1²

    No cross terms, no curvature in Δz_2 or Δz_3 directions. Justified
    when (a) the response is approximately separable across bin shifts
    at quadratic order, and (b) Δz_2, Δz_3 priors are narrow enough that
    their quadratic contribution is sub-tolerance.

    Diagonal of L is handled via √L_ii expanded then squared back to keep
    L_ii ≥ 0 for any Δz in the prior.
    """
    def __init__(self, nz, ID, ellmax, N, epsilon=1e-6, epsilon_hess=1e-2,
                 Nside=256, bias=None):
        self.N_bins = len(nz)
        self.params_fid, cl_G_fid = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N)
        self.L_fid = np.linalg.cholesky(cl_G_fid.T).T
        diag_idx = np.arange(self.N_bins)
        self.sqrt_L_diag_fid = np.sqrt(self.L_fid[diag_idx, diag_idx])

        # Gradient (all directions)
        grad = grad_params_L(nz, ID, ellmax, N, epsilon, Nside, bias)
        self.grad_params, self.grad_L, self.grad_sqrt_L_diag = grad.compute_grad()

        eh = epsilon_hess

        # h_00: perturb Δz_0
        Dz_p0 = np.zeros(self.N_bins); Dz_p0[0] = eh
        Dz_m0 = np.zeros(self.N_bins); Dz_m0[0] = -eh
        params_p0, cl_G_p0 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_p0)
        params_m0, cl_G_m0 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_m0)
        L_p0 = np.linalg.cholesky(cl_G_p0.T).T
        L_m0 = np.linalg.cholesky(cl_G_m0.T).T
        self.hess_L_00 = (L_p0 + L_m0 - 2 * self.L_fid) / eh**2
        self.hess_sqrt_L_diag_00 = (np.sqrt(L_p0[diag_idx, diag_idx])
                                    + np.sqrt(L_m0[diag_idx, diag_idx])
                                    - 2 * self.sqrt_L_diag_fid) / eh**2
        self.hess_params_00 = (params_p0 + params_m0 - 2 * self.params_fid) / eh**2

        # h_11: perturb Δz_1
        Dz_p1 = np.zeros(self.N_bins); Dz_p1[1] = eh
        Dz_m1 = np.zeros(self.N_bins); Dz_m1[1] = -eh
        params_p1, cl_G_p1 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_p1)
        params_m1, cl_G_m1 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_m1)
        L_p1 = np.linalg.cholesky(cl_G_p1.T).T
        L_m1 = np.linalg.cholesky(cl_G_m1.T).T
        self.hess_L_11 = (L_p1 + L_m1 - 2 * self.L_fid) / eh**2
        self.hess_sqrt_L_diag_11 = (np.sqrt(L_p1[diag_idx, diag_idx])
                                    + np.sqrt(L_m1[diag_idx, diag_idx])
                                    - 2 * self.sqrt_L_diag_fid) / eh**2
        self.hess_params_11 = (params_p1 + params_m1 - 2 * self.params_fid) / eh**2

    def L(self, Deltaz):
        diag_idx = np.arange(self.N_bins)
        L = self.L_fid.copy()
        L += np.einsum('kijl,k->ijl', self.grad_L, Deltaz)
        L += 0.5 * Deltaz[0]**2 * self.hess_L_00
        L += 0.5 * Deltaz[1]**2 * self.hess_L_11
        sqrt_diag = (self.sqrt_L_diag_fid
                     + np.einsum('kil,k->il', self.grad_sqrt_L_diag, Deltaz)
                     + 0.5 * Deltaz[0]**2 * self.hess_sqrt_L_diag_00
                     + 0.5 * Deltaz[1]**2 * self.hess_sqrt_L_diag_11)
        L[diag_idx, diag_idx] = sqrt_diag**2
        return L

    def cl_G(self, Deltaz):
        L = self.L(Deltaz)
        return np.einsum('kil,kjl->ijl', L, L)

    def params(self, Deltaz):
        return (self.params_fid
                + np.einsum('kjl,k->jl', self.grad_params, Deltaz)
                + 0.5 * Deltaz[0]**2 * self.hess_params_00
                + 0.5 * Deltaz[1]**2 * self.hess_params_11)

class L_params_deltaz_second_order_taylor_cross:
    def __init__(self, nz, ID, ellmax, N, epsilon=1e-6, epsilon_hess=1e-4, Nside=256, bias=None):
        self.N_bins = len(nz)
        self.params_fid, cl_G_fid = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N)
        self.L_fid = np.linalg.cholesky(cl_G_fid.T).T
        diag_idx = np.arange(self.N_bins)
        self.sqrt_L_diag_fid = np.sqrt(self.L_fid[diag_idx, diag_idx])

        # Gradient
        grad = grad_params_L(nz, ID, ellmax, N, epsilon, Nside, bias)
        self.grad_params, self.grad_L, self.grad_sqrt_L_diag = grad.compute_grad()

        # Hessian h00: perturb Delta z_1
        eh = epsilon_hess
        Dz_p0 = np.zeros(self.N_bins); Dz_p0[0] = eh
        Dz_m0 = np.zeros(self.N_bins); Dz_m0[0] = -eh
        params_p0, cl_G_p0 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_p0)
        params_m0, cl_G_m0 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_m0)
        L_p0 = np.linalg.cholesky(cl_G_p0.T).T
        L_m0 = np.linalg.cholesky(cl_G_m0.T).T
        self.hess_L_00 = (L_p0 + L_m0 - 2 * self.L_fid) / eh**2
        self.hess_sqrt_L_diag_00 = (np.sqrt(L_p0[diag_idx, diag_idx])
                                   + np.sqrt(L_m0[diag_idx, diag_idx])
                                   - 2 * self.sqrt_L_diag_fid) / eh**2
        self.hess_params_00 = (params_p0 + params_m0 - 2 * self.params_fid) / eh**2

        # Hessian h11: perturb Delta z_2
        Dz_p1 = np.zeros(self.N_bins); Dz_p1[1] = eh
        Dz_m1 = np.zeros(self.N_bins); Dz_m1[1] = -eh
        params_p1, cl_G_p1 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_p1)
        params_m1, cl_G_m1 = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_m1)
        L_p1 = np.linalg.cholesky(cl_G_p1.T).T
        L_m1 = np.linalg.cholesky(cl_G_m1.T).T
        self.hess_L_11 = (L_p1 + L_m1 - 2 * self.L_fid) / eh**2
        self.hess_sqrt_L_diag_11 = (np.sqrt(L_p1[diag_idx, diag_idx])
                                   + np.sqrt(L_m1[diag_idx, diag_idx])
                                   - 2 * self.sqrt_L_diag_fid) / eh**2
        self.hess_params_11 = (params_p1 + params_m1 - 2 * self.params_fid) / eh**2

        # Hessian h10: perturb Delta z_1 and Delta z_2 jointly
        Dz_pp = np.zeros(self.N_bins); Dz_pp[0] = eh; Dz_pp[1] = eh
        Dz_pm = np.zeros(self.N_bins); Dz_pm[0] = eh; Dz_pm[1] = -eh
        Dz_mp = np.zeros(self.N_bins); Dz_mp[0] = -eh; Dz_mp[1] = eh
        Dz_mm = np.zeros(self.N_bins); Dz_mm[0] = -eh; Dz_mm[1] = -eh
        params_pp, cl_G_pp = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_pp)
        params_pm, cl_G_pm = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_pm)
        params_mp, cl_G_mp = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_mp)
        params_mm, cl_G_mm = compute_cl_G_and_params(ID, nz, bias, ellmax, Nside, N, Dz_mm)
        L_pp = np.linalg.cholesky(cl_G_pp.T).T
        L_pm = np.linalg.cholesky(cl_G_pm.T).T
        L_mp = np.linalg.cholesky(cl_G_mp.T).T
        L_mm = np.linalg.cholesky(cl_G_mm.T).T
        self.hess_L_10 = (L_pp - L_pm - L_mp + L_mm) / (4 * eh**2)
        self.hess_sqrt_L_diag_10 = (np.sqrt(L_pp[diag_idx, diag_idx])
                                   - np.sqrt(L_pm[diag_idx, diag_idx])
                                   - np.sqrt(L_mp[diag_idx, diag_idx])
                                   + np.sqrt(L_mm[diag_idx, diag_idx])) / (4 * eh**2)
        self.hess_params_10 = (params_pp - params_pm - params_mp + params_mm) / (4 * eh**2)

    def L(self, Deltaz):
        L = self.L_fid.copy()
        # Off-diagonal: regular Taylor + h00 + h11 + h10
        L += np.einsum('kijl,k->ijl', self.grad_L, Deltaz)
        L += 0.5 * Deltaz[0]**2 * self.hess_L_00
        L += 0.5 * Deltaz[1]**2 * self.hess_L_11
        L += Deltaz[0] * Deltaz[1] * self.hess_L_10
        # Diagonal: sqrt Taylor + h00 + h11 + h10, then square
        diag_idx = np.arange(self.N_bins)
        sqrt_diag = (self.sqrt_L_diag_fid 
                    + np.einsum('kil,k->il', self.grad_sqrt_L_diag, Deltaz)
                    + 0.5 * Deltaz[0]**2 * self.hess_sqrt_L_diag_00   # <-- THIS
                    + 0.5 * Deltaz[1]**2 * self.hess_sqrt_L_diag_11
                    + Deltaz[0] * Deltaz[1] * self.hess_sqrt_L_diag_10)
        L[diag_idx, diag_idx] = sqrt_diag**2
        return L

    def cl_G(self, Deltaz):
        L = self.L(Deltaz)
        return np.einsum('kil,kjl->ijl', L, L)

    def params(self, Deltaz):
        return (self.params_fid
                + np.einsum('kjl,k->jl', self.grad_params, Deltaz)
                + 0.5 * Deltaz[0]**2 * self.hess_params_00
                + 0.5 * Deltaz[1]**2 * self.hess_params_11
                + Deltaz[0] * Deltaz[1] * self.hess_params_10)
    
