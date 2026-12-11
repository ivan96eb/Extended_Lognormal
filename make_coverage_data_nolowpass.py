"""
Coverage-test data WITHOUT the low-pass: shear made at Nside 1024 and pixel-averaged to Nside 256, like real data,
for the 50 IDs of the hmcode_center50 coverage test. Also builds the KaRMMa run folder for them.

Data recipe, per ID and tomographic bin:
    1. kappa_hr (Nside 1024, gptg.sims.GowerStSim)
    2. kappa_lm = map2alm(kappa_hr, lmax = 2 * 1024)
    3. Kaiser-Squires: E_lm = -sqrt((l+2)(l-1) / (l(l+1))) kappa_lm, B_lm = 0
    4. inverse spin-2 SHT at Nside 1024 -> (g1, g2)
    5. ud_grade (g1, g2) to Nside 256 (pixel average of the shear, no low-pass)
    6. g_obs = rng.normal(g, sigma_e / sqrt(N)) * mask, rng = default_rng([8000, ID])
The noise is the SAME realization as the low-passed data of the hmcode_center50 test (same seed, same draw order,
same N, mask, sigma_e), so each new data file differs from its low-passed counterpart only in the shear signal and
the two coverage tests can be compared chain by chain. Steps 3-4 and 6 follow create_karmma_dataset_coverage_test_gowerst.py
(repo backup 2026-11-30); the stored 'kappa' (not read by KaRMMa) is ud_grade(kappa_hr, 256), also without low-pass.

Writes
    DATA_DIR/data_{ID}.h5                 (never overwrites: re-running skips IDs that are done)
    RUN_DIR/id{ID}/karmma_config.yaml     copy of the hmcode_center50 config, only datafile and io_dir changed
    RUN_DIR/id{ID}/test.sbatch            job name karmma_covnl_id{ID}
    RUN_DIR/submit_all.sh, push_to_hpc.sh, pull_from_hpc.sh, build.log

Usage (environment ccl-env-dev; ~2-3 min per ID, ~2 h for 50: run it in a screen):
    python make_coverage_data_nolowpass.py --check 44   # one ID in memory, writes nothing: noise == low-passed file's?
    python make_coverage_data_nolowpass.py              # all 50 IDs + the run folder
"""
import os
import sys
import time
import logging
import argparse
import warnings
import numpy as np
import healpy as hp
import h5py
from scipy.integrate import IntegrationWarning

from gptg.sims import GowerStSim, cosmology_params
from gptg.nz import load_nz

warnings.filterwarnings('ignore', category=IntegrationWarning)   # shell integrals of the lensing kernel

NSIDE_HR, NSIDE, LMAX_HR = 1024, 256, 2 * 1024
N_BINS, SIGMA_E, SEED_BASE = 4, 0.261, 8000
NOISE_FILE = '/spiff/ivanespinoza/KaRMMa_data/karmma_runs/data.h5'                  # N maps and mask (as before)

RUNS       = '/spiff/ivanespinoza/KaRMMa_data/photo_z_derivatives/maybe_fixed_karmma_runs/'
REF_NAME   = 'karmma_runs_dif_sims_coverage_test_gowerst_hmcode_center50'            # low-passed test (IDs, configs)
RUN_NAME   = REF_NAME + '_nolowpass'
REF_DIR    = RUNS + REF_NAME + '/'
RUN_DIR    = RUNS + RUN_NAME + '/'
REF_DATA   = '/spiff/ivanespinoza/KaRMMa_data/ds_different_ids/datasets_coverage_test_gowerst/'
DATA_DIR   = '/spiff/ivanespinoza/KaRMMa_data/ds_different_ids/datasets_coverage_test_gowerst_nolowpass/'

H          = 'ivanespinoza@filexfer.hpc.arizona.edu'
H_BASE     = '/groups/erozo/ivanespinoza/ds_different_ids/'
H_REF_RUN  = H_BASE + 'maybe_fixed_karmma_runs/' + REF_NAME + '/'
H_RUN      = H_BASE + 'maybe_fixed_karmma_runs/' + RUN_NAME + '/'
H_REF_DATA = H_BASE + 'datasets_coverage_test_gowerst/'
H_DATA     = H_BASE + 'datasets_coverage_test_gowerst_nolowpass/'


def coverage_ids():
    """The 50 IDs of the low-passed test, from its selection.txt."""
    with open(REF_DIR + 'selection.txt') as f:
        return [int(line.split()[0]) for line in f if line.strip() and not line.startswith('#')]


def shear_hr(kappa_hr):
    """Steps 2-4: E-mode shear (g1, g2) at Nside 1024 from kappa_hr, kappa_lm up to LMAX_HR."""
    alm = hp.map2alm(kappa_hr, lmax=LMAX_HR, use_pixel_weights=True)
    ell, _ = hp.Alm.getlm(LMAX_HR)
    ell = ell.astype(float)
    fac = np.zeros_like(ell)
    good = ell > 0
    fac[good] = -np.sqrt((ell[good] + 2) * (ell[good] - 1) / (ell[good] * (ell[good] + 1)))
    _, g1, g2 = hp.alm2map([np.zeros_like(alm), fac * alm, np.zeros_like(alm)], NSIDE_HR, lmax=LMAX_HR)
    return g1, g2


def make(ID, nz, N, mask):
    """Everything that goes into data_{ID}.h5."""
    sigma = SIGMA_E / np.sqrt(N + 1e-25)
    theta = cosmology_params(ID)[:6].copy()
    theta[1] *= np.sqrt(theta[0] / 0.3)                                            # sigma8 -> S8
    K = GowerStSim(ID, nz).kappa_hr()
    g1, g2, kappa = np.zeros((N_BINS, len(mask))), np.zeros((N_BINS, len(mask))), np.zeros((N_BINS, len(mask)))
    for i in range(N_BINS):
        a, b     = shear_hr(K[i])
        g1[i]    = hp.ud_grade(a, NSIDE) * mask                                      # step 5
        g2[i]    = hp.ud_grade(b, NSIDE) * mask
        kappa[i] = hp.ud_grade(K[i], NSIDE)
    del K
    rng = np.random.default_rng([SEED_BASE, ID])                                    # step 6, same draws as before
    g1_obs, g2_obs = np.zeros_like(g1), np.zeros_like(g2)
    for i in range(N_BINS):
        g1_obs[i] = rng.normal(g1[i], sigma[i]) * mask
        g2_obs[i] = rng.normal(g2[i], sigma[i]) * mask
    return dict(N=N, g1_obs=g1_obs, g2_obs=g2_obs, kappa=kappa, mask=mask, theta=theta), (g1, g2)


def check(ID, nz, N, mask):
    """Noise of the new data == noise of the low-passed file (to rounding)? Writes nothing."""
    d, (g1, g2) = make(ID, nz, N, mask)
    with h5py.File(REF_DATA + f'data_{ID}.h5', 'r') as f:
        ref = {k: f[k][()] for k in f}
    m = mask.astype(bool)
    sig = (SIGMA_E / np.sqrt(N + 1e-25))[:, m]
    for i in range(N_BINS):
        noise_new = (d['g1_obs'][i] - g1[i])[m] / sig[i]
        # the low-passed file's noise: its g1_obs minus its own (low-passed) shear signal
        k_lp = ref['kappa'][i]
        alm = hp.map2alm(k_lp, lmax=2 * NSIDE, use_pixel_weights=True)
        ell, _ = hp.Alm.getlm(2 * NSIDE); ell = ell.astype(float); fac = np.zeros_like(ell); g = ell > 0
        fac[g] = -np.sqrt((ell[g] + 2) * (ell[g] - 1) / (ell[g] * (ell[g] + 1)))
        _, s1, _ = hp.alm2map([np.zeros_like(alm), fac * alm, np.zeros_like(alm)], NSIDE, lmax=2 * NSIDE)
        noise_ref = (ref['g1_obs'][i] - s1 * mask)[m] / sig[i]
        dsig = (g1[i] - s1 * mask)[m]
        print(f'ID {ID} bin {i+1}: noise new vs low-passed file, max |diff| = {np.abs(noise_new - noise_ref).max():.1e} '
              f'(in units of sigma); signal new - low-passed: rms {dsig.std():.2e} = {dsig.std() / sig[i].mean():.3f} sigma_noise', flush=True)
    print(f'theta {d["theta"]} == low-passed file: {np.allclose(d["theta"], ref["theta"], rtol=1e-12)}; '
          f'N, mask identical: {np.array_equal(N, ref["N"]) and np.array_equal(mask, ref["mask"])}')


def write_run_folder(ids):
    """idN/karmma_config.yaml + test.sbatch from the low-passed test, and the HPC helper scripts."""
    submit = ['#!/bin/bash', f'# {RUN_NAME}: {len(ids)} jobs. Run from {H_RUN} so the .out/.err logs land there:',
              f'#   cd {H_RUN} && bash submit_all.sh']
    for ID in ids:
        cfg = open(REF_DIR + f'id{ID}/karmma_config.yaml').read()
        sb  = open(REF_DIR + f'id{ID}/test.sbatch').read()
        for old, new in [(H_REF_DATA + f'data_{ID}.h5', H_DATA + f'data_{ID}.h5'), (H_REF_RUN + f'id{ID}/', H_RUN + f'id{ID}/')]:
            assert cfg.count(old) == 1, f'id{ID}: {old} found {cfg.count(old)} times in the reference config'
            cfg = cfg.replace(old, new)
        assert sb.count(H_REF_RUN + f'id{ID}/') == 1 and sb.count('karmma_covhm_') == 3, f'id{ID}: unexpected reference sbatch'
        sb = sb.replace(H_REF_RUN, H_RUN).replace('karmma_covhm_', 'karmma_covnl_')
        os.makedirs(RUN_DIR + f'id{ID}', exist_ok=True)
        open(RUN_DIR + f'id{ID}/karmma_config.yaml', 'w').write(cfg)
        open(RUN_DIR + f'id{ID}/test.sbatch', 'w').write(sb)
        submit.append(f'sbatch {H_RUN}id{ID}/test.sbatch')
    files = ' '.join(DATA_DIR + f'data_{ID}.h5' for ID in ids)
    push = f"""#!/bin/bash
# Copy this coverage test (no low-pass data) to the HPC: run folder + the 50 data files. One login (password + Duo).
# Training set, G3Emulator and KaRMMa code are NOT copied: already on the HPC from the hmcode_center50 test.
# Usage:  bash push_to_hpc.sh --dry-run   (lists what would be copied, changes nothing)
#         bash push_to_hpc.sh
set -e
H={H}
CP="$HOME/.ssh/cm-covnl-%r@%h:%p"
SSH="ssh -o ControlMaster=auto -o ControlPath=$CP -o ControlPersist=15m"
OPT="-avz --ignore-existing $1"   # never overwrites files that already exist on the HPC
for f in {files}; do [ -f "$f" ] || {{ echo "missing $f: run make_coverage_data_nolowpass.py first"; exit 1; }}; done
ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=15m -fN $H   # authenticate once
ssh -o ControlPath="$CP" $H "mkdir -p {H_DATA}"

rsync $OPT -e "$SSH" {RUN_DIR} $H:{H_RUN}
rsync $OPT -e "$SSH" {files} $H:{H_DATA}

ssh -o ControlPath="$CP" -O exit $H 2>/dev/null || true
echo "done$( [ -n "$1" ] && echo ' (dry run, nothing copied)')"
"""
    pull = f"""#!/bin/bash
# Bring the {len(ids)} chains (idN/) and the karmma_covnl_idN.out/.err logs back from the HPC into this folder.
# One login (password + Duo). Never deletes local files; only adds/updates.
# Usage:  bash pull_from_hpc.sh --dry-run   (lists what would be copied, changes nothing)
#         bash pull_from_hpc.sh
set -e
H={H}
CP="$HOME/.ssh/cm-covnl-pull-%r@%h:%p"
ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=15m -fN $H   # authenticate once

rsync -avz $1 -e "ssh -o ControlPath=$CP" --include='id*/***' --include='karmma_covnl_id*.out' --include='karmma_covnl_id*.err' \\
      --exclude='*' $H:{H_RUN} {RUN_DIR}

ssh -o ControlPath="$CP" -O exit $H 2>/dev/null || true
echo "done$( [ -n "$1" ] && echo ' (dry run, nothing copied)')"
n=$(ls -d {RUN_DIR}id*/ | while read d; do ls $d/sample_*.h5 2>/dev/null | wc -l; done | awk '$1>0' | wc -l)
echo "local folders with samples: $n / {len(ids)}"
"""
    for name, text in [('submit_all.sh', '\n'.join(submit) + '\n'), ('push_to_hpc.sh', push), ('pull_from_hpc.sh', pull)]:
        open(RUN_DIR + name, 'w').write(text)
        os.chmod(RUN_DIR + name, 0o755)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', type=int, default=None, help='one ID in memory, compare its noise with the low-passed file')
    a = ap.parse_args()
    nz = load_nz(N_BINS)
    with h5py.File(NOISE_FILE, 'r') as f:
        mask, N = f['mask'][()], f['N'][()]
    if a.check is not None:
        check(a.check, nz, N, mask)
        return

    ids = coverage_ids()
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RUN_DIR, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                        handlers=[logging.FileHandler(RUN_DIR + 'build.log'), logging.StreamHandler(sys.stdout)])
    logging.getLogger('healpy').setLevel(logging.WARNING)
    logging.info(f'{len(ids)} IDs from {REF_DIR}selection.txt -> data {DATA_DIR}, runs {RUN_DIR}')
    done, skipped, failed = 0, 0, []
    for ID in ids:
        out = DATA_DIR + f'data_{ID}.h5'
        if os.path.exists(out):
            skipped += 1
            continue
        t = time.time()
        try:
            d, _ = make(ID, nz, N, mask)
            with h5py.File(out + '.tmp', 'w') as f:                                   # rename at the end: no half files
                for k in ['N', 'g1_obs', 'g2_obs', 'kappa', 'mask', 'theta']:
                    f.create_dataset(k, data=d[k])
            os.rename(out + '.tmp', out)
            done += 1
            logging.info(f'[ID={ID}] wrote {out} in {time.time() - t:.0f} s')
        except Exception as e:
            failed.append(ID)
            logging.exception(f'[ID={ID}] FAILED: {e}')
    write_run_folder(ids)
    logging.info(f'Summary: {done} written, {skipped} already there, {len(failed)} failed' + (f': {failed}' if failed else ''))
    logging.info(f'Run folder: {RUN_DIR} (idN/, submit_all.sh, push_to_hpc.sh, pull_from_hpc.sh)')


if __name__ == '__main__':
    main()
