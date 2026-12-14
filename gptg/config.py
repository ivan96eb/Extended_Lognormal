"""
Where the inputs live, and the settings of the route. build_training_set.py, gptg.training,
gptg.calibrate and single_sim.ipynb all read them from here, so a change here changes all of them.
"""
# === route settings ===
N_BINS       = 4
NSIDE        = 256
GEN_LMAX     = 3 * NSIDE - 1       # band limit of the Gaussian field and of the G3 fit target
L_LP         = 2 * NSIDE           # low-pass of the mocks and of kappa_lp_pix
ELLMAX       = 7 * NSIDE // 2 - 1  # theory C_ell up to here (the Gaussianization uses all of it)
FIT_WEIGHTS  = 'pdf'               # G3 fit weights: 'pdf' (phi(x)) or None
EPSILON      = 1e-3                # Taylor gradient step in Delta z
EPS_HESS     = 1e-2                # Taylor Hessian step in Delta z
THEORY_MODEL = 'hmcode_corrected'  # gptg.theory.MODELS ('halofit_bias' = the theory of the older training sets)

# === inputs ===
SIM_DIR    = '/spiff/ssarnabo/GowerStSims/'                                    # sim00001/, sim00002/, ...
COSMO_PATH = '/spiff/ssarnabo/GowerStSims/IvanData/GowerStCosmoPars.npy'       # row ID-1: (Omega_m, sigma8, w, omega_b, h, n_s, m_nu)
NZ_PATH    = '/spiff/ivanespinoza/KaRMMa_data/source_distributions/desy3/'     # source_bin{1..4}.npy, each (z, n(z))
BIAS_PATH  = '/spiff/ivanespinoza/KaRMMa_data/photo_z_derivatives/bias.npy'    # sim / theory ratio of the 'halofit_bias' theory only
CORRECTION_PATH = '/spiff/ivanespinoza/KaRMMa_data/cl_correction/hmcode_correction.npz'   # b(ell; theta) of 'hmcode_corrected' (cl_correction.ipynb, step 8)
# Effective window W_ell of the Nside-256 mocks (read by gptg.mocks.pixel_window): pixelization + aliasing from
# ell' > 767, measured from an Nside-4096 Gaussian field (ID 44 bin-1 spectrum) ud_graded to 256: made by
# archive/get_pixwin.ipynb (unseeded); make_pixel_window.py is the maintained, seeded version. Same file as
# KaRMMa's coverage runs. The Nside-1024 window of the C_ell correction b(ell; theta) is healpy's (cl_correction.ipynb).
PW_PATH    = '/spiff/ivanespinoza/KaRMMa_data/pixel_window_functions/pixwin_Nside_256.npy'
