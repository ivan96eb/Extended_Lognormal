import numpy as np 
trapz = np.trapezoid if np.lib.NumpyVersion(np.__version__) >= '2.0.0' else np.trapz
def shift_nz(z, nz, delta_z):
    z_shifted = z + delta_z
    n = nz.copy()

    mask = z_shifted < 0
    if mask.any():
        iz0 = np.where(~mask)[0][0]

        # Interpolate n at z=0 exactly
        z_lo, z_hi = z_shifted[iz0 - 1], z_shifted[iz0]
        n_lo, n_hi = n[iz0 - 1], n[iz0]
        n_at_zero  = n_lo + (n_hi - n_lo) * (0.0 - z_lo) / (z_hi - z_lo)

        # Integrate lost flux up to z=0
        z_neg = np.append(z_shifted[mask], 0.0)
        n_neg = np.append(n[mask], n_at_zero)
        A = trapz(n_neg, z_neg)

        # Deposit A into first bin, on top of the interpolated boundary value
        n_left    = n_at_zero + 2 * A / z_hi
        z_shifted = np.concatenate([[0.0], z_shifted[iz0:]])
        n         = np.concatenate([[n_left], n[iz0:]])

    return z_shifted, n

def shift_nz_all(nz, delta_z_shifts):

    shifted_nz = []
    for i, dz in enumerate(delta_z_shifts):
        z, n = nz[i][0], nz[i][1]
        z_s, n_s = shift_nz(z, n, dz)
        shifted_nz.append(np.array([z_s, n_s]))
    return shifted_nz