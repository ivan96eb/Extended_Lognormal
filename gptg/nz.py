"""
Source redshift distributions and their photo-z shifts.

n(z) of each tomographic bin is a (2, N_z) array (z, n). A photo-z shift Delta z moves the whole
distribution, z -> z + Delta z. For Delta z < 0, the part pushed below z = 0 is not dropped: its
integral is added to the first bin at z = 0, so the distribution keeps its normalization.

Contents
    load_nz        the DES Y3 source n(z) of all bins
    shift_nz       one bin
    shift_nz_all   all bins (returns the input unchanged if every Delta z is 0)

Same output as fitter.delta_z_shifter.
"""
import os
import numpy as np
from .config import NZ_PATH

trapz = np.trapezoid if np.lib.NumpyVersion(np.__version__) >= '2.0.0' else np.trapz


def load_nz(n_bins=4, path=NZ_PATH):
    return [np.load(os.path.join(path, f'source_bin{i+1}.npy')) for i in range(n_bins)]


def shift_nz(z, nz, delta_z):
    z_shifted = z + delta_z
    n = nz.copy()

    mask = z_shifted < 0
    if mask.any():
        iz0 = np.where(~mask)[0][0]

        # n at z = 0 exactly, by linear interpolation
        z_lo, z_hi = z_shifted[iz0 - 1], z_shifted[iz0]
        n_lo, n_hi = n[iz0 - 1], n[iz0]
        n_at_zero  = n_lo + (n_hi - n_lo) * (0.0 - z_lo) / (z_hi - z_lo)

        # integral of the part below z = 0 ...
        z_neg = np.append(z_shifted[mask], 0.0)
        n_neg = np.append(n[mask], n_at_zero)
        A = trapz(n_neg, z_neg)

        # ... deposited in the first bin, on top of n(0)
        n_left    = n_at_zero + 2 * A / z_hi
        z_shifted = np.concatenate([[0.0], z_shifted[iz0:]])
        n         = np.concatenate([[n_left], n[iz0:]])

    return z_shifted, n


def shift_nz_all(nz, delta_z):
    """nz shifted by delta_z (one value per bin); nz itself if all delta_z are 0."""
    if np.all(np.asarray(delta_z) == 0):
        return nz
    return [np.array(shift_nz(nz[i][0], nz[i][1], dz)) for i, dz in enumerate(delta_z)]
