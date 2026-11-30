import numpy as np 
from scipy.special import eval_legendre
from scipy.interpolate import interp1d
from joblib import Parallel, delayed
from .Gn import Gn
from .gauss_hermite import get_gh_nodes_weights


def F_gauss_hermite_single(n, params_i, params_j, xi_g,
                           n_nodes=40,
                           precomputed=None):
    if precomputed is None:
        y_nodes, y_weights = get_gh_nodes_weights(n_nodes)
    else:
        y_nodes, y_weights = precomputed

    cov = np.array([[1.0, xi_g],
                    [xi_g, 1.0]])
    L = np.linalg.cholesky(cov)  

    # We build tensor product nodes and weights 
    YI, YJ = np.meshgrid(y_nodes, y_nodes, indexing='ij')
    WI, WJ = np.meshgrid(y_weights, y_weights, indexing='ij')

    # We map to X coordinates
    Ystack = np.stack([YI.ravel(), YJ.ravel()], axis=1)   
    Xstack = (L @ Ystack.T).T                             

    xi_vals = Xstack[:, 0]
    xj_vals = Xstack[:, 1]

    Gn_i = Gn(xi_vals, n, params_i)
    Gn_j = Gn(xj_vals, n, params_j)

    integrand = Gn_i * Gn_j * (WI * WJ).ravel()
    result = integrand.sum()
    return result

def build_lookup_table(n, params_i,params_j, xi_g_values, pre,nnodes=20):
    results = []
    for xi_g in xi_g_values:
        result = F_gauss_hermite_single(n, params_i,params_j, xi_g, nnodes,pre)
        results.append(result)
    return np.array(results)

def G3_coefficients(params_i, params_j):
    """
    Writing G3 as  kappa = beta * (exp(a x - a^2/2) - 1) + gamma x,
    with beta = 1/(1+c) and gamma = b/(1+c), the NL correlation function is
        xi_NG = beta_i beta_j (exp(a_i a_j xi_G) - 1)
                + xi_G (gamma_i gamma_j + a_j beta_j gamma_i + a_i beta_i gamma_j)
    Returns (beta_i beta_j, a_i a_j, linear coefficient).
    """
    a_i, b_i, c_i = params_i
    a_j, b_j, c_j = params_j
    beta_i, beta_j   = 1/(1+c_i), 1/(1+c_j)
    gamma_i, gamma_j = b_i*beta_i, b_j*beta_j
    lin = gamma_i*gamma_j + a_j*beta_j*gamma_i + a_i*beta_i*gamma_j
    return beta_i*beta_j, a_i*a_j, lin

def F_G3(xi_g, amp, aa, lin):
    """
    Closed-form xi_NG(xi_G) for G3 and its derivative wrt xi_G.
    """
    e = np.exp(aa*xi_g)
    return amp*(e - 1) + lin*xi_g, amp*aa*e + lin

def invert_F_G3(xi_NG, params_i, params_j, tol=1e-14, max_iter=100):
    """
    Solves xi_NG = F_G3(xi_G) for xi_G with Newton's method.
    For a_i a_j > 0 and a non-negative linear coefficient, F_G3 is increasing
    and convex on the whole real line, so the root is unique and Newton started
    at xi_G = 1 converges (monotonically after at most one step).
    Targets outside [F(-1), F(1)] give |xi_G| > 1 and are NOT clipped: this
    happens when cl_NG holds more ell than the variance constraint of the fit
    (e.g. cl up to 7*Nside/2 with the constraint up to 3*Nside), and the old
    lookup table extrapolated there as well. Clipping would distort cl_G.
    Returns None if the parameters are outside that regime.
    """
    amp, aa, lin = G3_coefficients(params_i, params_j)
    if not (amp > 0 and aa > 0 and lin >= 0):
        return None
    target = np.asarray(xi_NG, dtype=float)
    xi_g   = np.ones_like(target)
    for _ in range(max_iter):
        F, dF = F_G3(xi_g, amp, aa, lin)
        step  = (F - target) / dF
        xi_g  = xi_g - step
        if np.max(np.abs(step)) < tol:
            break
    return xi_g


def C_NG_to_C_G(cl_NG, fitted_params, N_bins, N, 
                          xig_grid_size=75, quad_order=3, Nnodes=16, 
                          n_jobs=4, v=0):
    """
    Converts non-Gaussian power spectrum to a gaussianized version
    given the parameters
    
    Parameters
    ----------
    cl_NG : array
        Non-Gaussian power spectrum
    fitted_params : array
        Parameters for Gn function for each z-bin
    N_bins : int
        Number of redshift bins
    N : int
        Parameter for Gn function
    xig_grid_size : int, optional
        Number of points in xi_g interpolation grid (default: 75).
        Only used for the lookup table (not for N = '2', nor N = '3' with a, b, c > 0)
    quad_order : int, optional
        Gauss-Legendre quadrature order multiplier (default: 3)
        Total points = quad_order * lmax
    Nnodes : int, optional
        Number of Gauss-Hermite nodes for F integral (default: 16).
        Only used for the lookup table
    n_jobs : int, optional
        Number of parallel jobs. -1 uses all cores (default: 4)
    v : int, optional
        Verbosity level for joblib (default: 0)
    
    Returns
    -------
    cl_G : array
        Gaussian power spectrum
    """    
    cl_G = np.zeros_like(cl_NG)
    
    # Determine number of quadrature points needed
    lmax_cl = cl_NG.shape[-1] - 1
    n_quad  = quad_order * lmax_cl
    
    # We compute Gauss-Legendre quadrature points and weights
    mu, w = np.polynomial.legendre.leggauss(n_quad)
    
    # Pre-compute Legendre polynomials, instead of computing them
    # each time 
    ell_array = np.arange(lmax_cl + 1)
    P_ell     = np.array([eval_legendre(ell, mu) for ell in ell_array])

    # Setup for lookup table
    xi_g_grid = np.linspace(-0.99999, 0.99999, xig_grid_size)
    pre       = get_gh_nodes_weights(Nnodes)
    
    def process_pair_optimized(i, j):
        params_i = fitted_params[i]
        params_j = fitted_params[j]
                
        # Cl_NG -> xi_NG 
        ell_col = ell_array[:, np.newaxis]
        arg = (2*ell_col + 1) * P_ell * cl_NG[i, j, :, np.newaxis]
        xi_NG = np.sum(arg, axis=0) / (4*np.pi)
        
        # xi_NG -> xi_G
        # N = 2: analytical relation.
        # N = 3: closed-form xi_NG(xi_G), inverted with Newton's method
        #        (falls back to the lookup table outside its regime).
        # Other cases: lookup table.
        xi_G = None
        if N == '2':
            alpha_i, beta_i = params_i
            alpha_j, beta_j = params_j
            xi_G = np.log(1 + xi_NG / (beta_i * beta_j)) / (alpha_i * alpha_j)
        elif N == '3':
            xi_G = invert_F_G3(xi_NG, params_i, params_j)
        if xi_G is None:
            F_values = build_lookup_table(N, params_i, params_j, xi_g_grid, pre, Nnodes)
            F_to_xi_g = interp1d(F_values, xi_g_grid, kind='linear',
                                fill_value='extrapolate')
            xi_G = F_to_xi_g(xi_NG)
        
        # xi_G -> Cl_G 
        integrand = P_ell * xi_G[np.newaxis, :]
        clG_ij = 2 * np.pi * np.sum(w[np.newaxis, :] * integrand, axis=1)
        clG_ij[:2] = 1e-20
        
        return i, j, clG_ij
    
    # Generate list of pairs to process
    pairs = [(i, j) for i in range(N_bins) for j in range(i + 1)]
    
    # Parallel computation
    results = Parallel(n_jobs=n_jobs, verbose=v)(
        delayed(process_pair_optimized)(i, j) for i, j in pairs
    )
    
    # We fill the cl_G array with our results.
    for i, j, clG_ij in results:
        cl_G[i, j] = clG_ij
        cl_G[j, i] = clG_ij
    
    # ell = 0,1 are zero. This gives problems
    # Instead, we make a positive definite matrix
    # with very small eigenvalues. 
    for l in [0, 1]:
        cl_G[:, :, l] = 1e-20 * np.eye(N_bins)
    
    return cl_G

def diagnose_cl_G(cl_G):
    problematic_ells   = []
    min_eigval_per_ell = []

    for test_l in range(0, cl_G.shape[2]):  
        eigvals = np.linalg.eigvalsh(cl_G[:,:,test_l])
        min_eigval = np.min(eigvals)
        min_eigval_per_ell.append(min_eigval)
        
        if min_eigval <= 0:
            problematic_ells.append(test_l)
            print(f"⚠️  l={test_l}: min eigenvalue = {min_eigval:.6e}")

    if len(problematic_ells) == 0:
        print("✓ All matrices are positive definite!")
        print(f"Minimum eigenvalue across all l: {np.min(min_eigval_per_ell):.6e}")
    else:
        print(f"\nFound {len(problematic_ells)} problematic ell values")
        print(f"First few: {problematic_ells[:10]}")