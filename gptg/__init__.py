"""
gptg: Gaussianized mocks of the Gower St convergence maps with the G3 point transformation
(Generalized Point Transformation of Gaussians, arXiv:2411.04759), and the KaRMMa training data
built from them.

Modules
    config        paths of the inputs on /spiff
    nz            source n(z) and photo-z shifts
    sims          Gower St sims: shells loaded once, kappa_hr(Delta z), fit target and kappa_lp_pix
    theory        theory C_ell of kappa: 'hmcode_corrected' (the default, config.THEORY_MODEL: HMcode x
                  per-cosmology correction from cl_correction.ipynb), 'hmcode_kappa', or 'halofit_bias'
                  (legacy: the theory of the older training sets)
    cl_correction the correction b(ell; theta) of 'hmcode_corrected': training (train_cl_correction) and
                  evaluation (ClCorrection); make_cl_correction.py (repo root) remakes its file
    g3            the G3 transform, its variance constraint and the fit to a kappa map
    cl_transform  C_ell of kappa -> C_ell of the Gaussian field (via the correlation functions)
    mocks         the forward model: cl_G + G3 params -> low-passed, pixel-window-convolved kappa mocks
    calibrate     (a, b) calibration so the low-passed mocks have the PDF of kappa_lp_pix
    taylor        second-order Taylor coefficients in Delta z by finite differences
    training      one sim through the whole route (fit, calibration, cl_G at any Delta z)
    plots         diagnostic plots: sim vs mocks, PDF and C_ell

Exploration (not used by build_training_set.py)
    sims          GowerStSim.kappa_ia: NLA intrinsic alignments from the same shells
    shear         kappa -> shear (KS), shape noise, the KaRMMa data file
    source_clustering  observed shear with source clustering (and optionally IA)

build_training_set.py (repo root) runs training for all sims and stacks the result for KaRMMa.

Docstrings that say 'same output as fitter.<...>' or name build_training_set_old_approach.py refer to the
code each module was checked against, bit for bit. Both were removed (old builder: ecdfe0a; fitter/: 12a0bc4)
and remain in the git history.
"""
