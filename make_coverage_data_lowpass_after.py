"""
Coverage-test data LOW-PASSED AFTER noise and masking: a deliberately naive test. For the 50 IDs of the
hmcode_center50 coverage test, take the no-low-pass data (make_coverage_data_nolowpass.py: shear at Nside 1024,
pixel-averaged to 256, plus noise, times mask) and low-pass the OBSERVED field. Also builds the KaRMMa run folder.

Recipe, per ID and tomographic bin (option (a): E and B both kept):
    1. (g1_obs, g2_obs) from DATA_SRC/data_{ID}.h5   (masked, noisy, not low-passed; zero outside the mask)
    2. spin-2 SHT at Nside 256 up to LMAX = 2 * 256 -> (E_lm, B_lm)
    3. inverse spin-2 SHT at Nside 256, lmax = LMAX, of (E_lm, B_lm) -> (g1, g2)
    4. g_obs = (g1, g2) * mask     (KaRMMa only reads pixels inside the mask, so this changes no inference)
N, mask, theta and kappa are copied unchanged from the no-low-pass file, so KaRMMa still assumes white noise of
sigma_e / sqrt(N) per pixel: that mismatch (plus mask-edge ringing / leakage) is what this test probes.
Same noise realization as the other two tests, so all three coverage tests can be compared chain by chain.

Writes
    DATA_DIR/data_{ID}.h5                 (never overwrites: re-running skips IDs that are done)
    RUN_DIR/id{ID}/karmma_config.yaml     copy of the hmcode_center50 config, only datafile and io_dir changed
    RUN_DIR/id{ID}/test.sbatch            job name karmma_covla_id{ID}
    RUN_DIR/submit_all.sh, push_to_hpc.sh, pull_from_hpc.sh, build.log

Usage (environment ccl-env-dev; a few seconds per ID):
    python make_coverage_data_lowpass_after.py --check 44   # one ID in memory, writes nothing: prints diagnostics
    python make_coverage_data_lowpass_after.py              # all 50 IDs + the run folder
"""
import os
import sys
import time
import logging
import argparse
import numpy as np
import healpy as hp
import h5py

NSIDE, N_BINS, SIGMA_E = 256, 4, 0.261
LMAX = 2 * NSIDE                                                                     # KaRMMa's low-pass

RUNS       = '/spiff/ivanespinoza/KaRMMa_data/photo_z_derivatives/maybe_fixed_karmma_runs/'
REF_NAME   = 'karmma_runs_dif_sims_coverage_test_gowerst_hmcode_center50'            # low-passed test (IDs, configs)
RUN_NAME   = REF_NAME + '_lowpass_after'
REF_DIR    = RUNS + REF_NAME + '/'
RUN_DIR    = RUNS + RUN_NAME + '/'
DS         = '/spiff/ivanespinoza/KaRMMa_data/ds_different_ids/'
REF_DATA   = DS + 'datasets_coverage_test_gowerst/'                                  # signal low-passed, then noise
DATA_SRC   = DS + 'datasets_coverage_test_gowerst_nolowpass/'                        # no low-pass at all (the input)
DATA_DIR   = DS + 'datasets_coverage_test_gowerst_lowpass_after/'                    # output

H          = 'ivanespinoza@filexfer.hpc.arizona.edu'
H_BASE     = '/groups/erozo/ivanespinoza/ds_different_ids/'
H_REF_RUN  = H_BASE + 'maybe_fixed_karmma_runs/' + REF_NAME + '/'
H_RUN      = H_BASE + 'maybe_fixed_karmma_runs/' + RUN_NAME + '/'
H_REF_DATA = H_BASE + 'datasets_coverage_test_gowerst/'
H_DATA     = H_BASE + 'datasets_coverage_test_gowerst_lowpass_after/'

KEYS = ['N', 'g1_obs', 'g2_obs', 'kappa', 'mask', 'theta']


def coverage_ids():
    """The 50 IDs of the low-passed test, from its selection.txt."""
    with open(REF_DIR + 'selection.txt') as f:
        return [int(line.split()[0]) for line in f if line.strip() and not line.startswith('#')]


def read(path):
    with h5py.File(path, 'r') as f:
        return {k: f[k][()] for k in KEYS}


def lowpass_spin2(g1, g2):
    """Steps 2-3: spin-2 SHT up to LMAX and back, E and B both kept."""
    alm = hp.map2alm([np.zeros_like(g1), g1, g2], lmax=LMAX, pol=True, use_pixel_weights=True)
    _, q, u = hp.alm2map(alm, NSIDE, lmax=LMAX, pol=True)
    return q, u


def make(ID):
    """Everything that goes into data_{ID}.h5 (N, mask, theta, kappa copied from the no-low-pass file)."""
    d = read(DATA_SRC + f'data_{ID}.h5')
    mask = d['mask']
    out = dict(d)
    out['g1_obs'], out['g2_obs'] = np.zeros_like(d['g1_obs']), np.zeros_like(d['g2_obs'])
    for i in range(N_BINS):
        q, u = lowpass_spin2(d['g1_obs'][i], d['g2_obs'][i])
        out['g1_obs'][i], out['g2_obs'][i] = q * mask, u * mask                       # step 4
    return out, d


def check(ID):
    """Diagnostics for one ID, writes nothing. All numbers are inside the mask, in units of sigma = sigma_e/sqrt(N)."""
    new, src = make(ID)
    ref = read(REF_DATA + f'data_{ID}.h5')
    m = src['mask'].astype(bool)
    sig = (SIGMA_E / np.sqrt(src['N'] + 1e-25))[:, m]
    print(f'ID {ID}: N, mask identical to the low-passed file: '
          f'{np.array_equal(src["N"], ref["N"]) and np.array_equal(src["mask"], ref["mask"])}; '
          f'theta identical: {np.array_equal(src["theta"], ref["theta"])}')
    print('  std(g/sigma) is ~1 when the noise dominates and the noise is white with the assumed sigma')
    for i in range(N_BINS):
        s = lambda g: (g[i][m] / sig[i]).std()
        dn = ((new['g1_obs'][i] - ref['g1_obs'][i])[m] / sig[i]).std()
        # noise-only part: low-pass a pure white-noise field with the same sigma and mask
        rng = np.random.default_rng([9999, ID, i])
        w = np.zeros_like(src['mask'], dtype=float)
        w[m] = rng.normal(0, sig[i])
        wq, _ = lowpass_spin2(w, np.zeros_like(w))
        var_ratio = ((wq[m] / sig[i]) ** 2).mean()
        print(f'  bin {i+1}: std(g1/sigma) no-low-pass {s(src["g1_obs"]):.3f}, low-passed file {s(ref["g1_obs"]):.3f}, '
              f'low-pass-after {s(new["g1_obs"]):.3f} | (low-pass-after - low-passed file) rms {dn:.3f} sigma | '
              f'white noise after low-pass: var ratio {var_ratio:.3f}')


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
        sb = sb.replace(H_REF_RUN, H_RUN).replace('karmma_covhm_', 'karmma_covla_')
        os.makedirs(RUN_DIR + f'id{ID}', exist_ok=True)
        open(RUN_DIR + f'id{ID}/karmma_config.yaml', 'w').write(cfg)
        open(RUN_DIR + f'id{ID}/test.sbatch', 'w').write(sb)
        submit.append(f'sbatch {H_RUN}id{ID}/test.sbatch')
    files = ' '.join(DATA_DIR + f'data_{ID}.h5' for ID in ids)
    push = f"""#!/bin/bash
# Copy this coverage test (low-pass AFTER noise + mask) to the HPC: run folder + the 50 data files. One login (password + Duo).
# Training set, G3Emulator and KaRMMa code are NOT copied: already on the HPC from the hmcode_center50 test.
# Usage:  bash push_to_hpc.sh --dry-run   (lists what would be copied, changes nothing)
#         bash push_to_hpc.sh
set -e
H={H}
CP="$HOME/.ssh/cm-covla-%r@%h:%p"
SSH="ssh -o ControlMaster=auto -o ControlPath=$CP -o ControlPersist=15m"
OPT="-avz --ignore-existing $1"   # never overwrites files that already exist on the HPC
for f in {files}; do [ -f "$f" ] || {{ echo "missing $f: run make_coverage_data_lowpass_after.py first"; exit 1; }}; done
ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=15m -fN $H   # authenticate once
ssh -o ControlPath="$CP" $H "mkdir -p {H_DATA}"

rsync $OPT -e "$SSH" {RUN_DIR} $H:{H_RUN}
rsync $OPT -e "$SSH" {files} $H:{H_DATA}

ssh -o ControlPath="$CP" -O exit $H 2>/dev/null || true
echo "done$( [ -n "$1" ] && echo ' (dry run, nothing copied)')"
"""
    pull = f"""#!/bin/bash
# Bring the {len(ids)} chains (idN/) and the karmma_covla_idN.out/.err logs back from the HPC into this folder.
# One login (password + Duo). Never deletes local files; only adds/updates.
# Usage:  bash pull_from_hpc.sh --dry-run   (lists what would be copied, changes nothing)
#         bash pull_from_hpc.sh
set -e
H={H}
CP="$HOME/.ssh/cm-covla-pull-%r@%h:%p"
ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=15m -fN $H   # authenticate once

rsync -avz $1 -e "ssh -o ControlPath=$CP" --include='id*/***' --include='karmma_covla_id*.out' --include='karmma_covla_id*.err' \\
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
    ap.add_argument('--check', type=int, default=None, help='one ID in memory, print diagnostics, write nothing')
    a = ap.parse_args()
    if a.check is not None:
        check(a.check)
        return

    ids = coverage_ids()
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RUN_DIR, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                        handlers=[logging.FileHandler(RUN_DIR + 'build.log'), logging.StreamHandler(sys.stdout)])
    logging.getLogger('healpy').setLevel(logging.WARNING)
    logging.info(f'{len(ids)} IDs from {REF_DIR}selection.txt, input {DATA_SRC} -> data {DATA_DIR}, runs {RUN_DIR}')
    done, skipped, failed = 0, 0, []
    for ID in ids:
        out = DATA_DIR + f'data_{ID}.h5'
        if os.path.exists(out):
            skipped += 1
            continue
        t = time.time()
        try:
            d, _ = make(ID)
            with h5py.File(out + '.tmp', 'w') as f:                                   # rename at the end: no half files
                for k in KEYS:
                    f.create_dataset(k, data=d[k])
            os.rename(out + '.tmp', out)
            done += 1
            logging.info(f'[ID={ID}] wrote {out} in {time.time() - t:.1f} s')
        except Exception as e:
            failed.append(ID)
            logging.exception(f'[ID={ID}] FAILED: {e}')
    write_run_folder(ids)
    logging.info(f'Summary: {done} written, {skipped} already there, {len(failed)} failed' + (f': {failed}' if failed else ''))
    logging.info(f'Run folder: {RUN_DIR} (idN/, submit_all.sh, push_to_hpc.sh, pull_from_hpc.sh)')


if __name__ == '__main__':
    main()
