import numpy as np
from scipy.interpolate import interp1d, UnivariateSpline

def BinnedCl(cl,nbins):
    ellmax = cl.shape[0] - 1
    
    # Create logarithmic bin edges (don't use ceil)
    bin_edges = np.logspace(np.log10(2), np.log10(ellmax), nbins + 1)
    
    # Convert to integers for indexing, but more carefully
    bin_edges_int = np.round(bin_edges).astype(int)
    
    # Ensure we don't exceed array bounds
    bin_edges_int = np.clip(bin_edges_int, 0, ellmax)
    
    # Remove duplicate edges (can happen after rounding)
    bin_edges_int = np.unique(bin_edges_int)
    actual_nbins = len(bin_edges_int) - 1
    
    binned_cl = np.zeros(actual_nbins)
    eff_ell = np.zeros(actual_nbins)
    
    for i in range(actual_nbins):
        lmin = bin_edges_int[i]
        lmax = bin_edges_int[i + 1]
        
        # Use proper slicing - lmax is exclusive
        if lmax > lmin:
            binned_cl[i] = np.mean(cl[lmin:lmax])
            eff_ell[i] = 0.5 * (lmin + lmax - 1)  # -1 because lmax is exclusive
        else:
            # Handle edge case where rounding created identical bins
            binned_cl[i] = cl[lmin]
            eff_ell[i] = lmin
        
        #print(f"Bin {i}: ell in [{lmin}, {lmax}), mean of {lmax-lmin} values")
    
    return eff_ell, binned_cl


def extrapolate_cl(eff_ell, binned_cl, ellmax, method='spline'):

    full_ell = np.arange(ellmax + 1)
    valid_mask = (binned_cl > 0) & np.isfinite(binned_cl)
    valid_eff_ell = eff_ell[valid_mask]
    valid_binned_cl = binned_cl[valid_mask]
    
    if method == 'linear':
        # Simple linear interpolation with extrapolation
        f = interp1d(valid_eff_ell, valid_binned_cl, 
                    kind='linear', fill_value='extrapolate')
        extrapolated_cl = f(full_ell)
        
    elif method == 'spline':
        # Cubic spline interpolation
        # Use log-log space for better behavior at high ell
        log_ell = np.log10(valid_eff_ell)
        log_cl = np.log10(valid_binned_cl)
        
        spline = UnivariateSpline(log_ell, log_cl, s=0, ext=0)  # ext=0 for extrapolation
        
        # Avoid log(0) by starting from ell=1
        log_full_ell = np.log10(np.maximum(full_ell, 1))
        extrapolated_cl = 10**spline(log_full_ell)
        extrapolated_cl[0] = 0  # Set ell=0 to zero
        
    return full_ell, extrapolated_cl

def smooth_pixwin(pixwin,N_ellbin):
    ellmax = pixwin.shape[0]-1
    eff_ell, smooth_pixwin = BinnedCl(pixwin,N_ellbin)
    _, interp_pixwin       = extrapolate_cl(eff_ell, smooth_pixwin,ellmax,method = 'linear')
    return interp_pixwin