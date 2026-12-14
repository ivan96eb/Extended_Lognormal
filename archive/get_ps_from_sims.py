import numpy as np 
import healpy as hp 
from fitter.GowerSt_map_maker import GowerStConvergenceIA_plus
# ========== SPECIFY HERE! =================================================
N_bins         = 6    # Set to 4, the # of desy3 zbins
Nside          = 256  # Fixed to karmma default 
max_ID         = 192  # Last GWSt ID w/ mnu = 0.06
outpath        = '/spiff/ivanespinoza/KaRMMa_data/training_data/roman/'
cosmology_path = '/spiff/ssarnabo/GowerStSims/IvanData/GowerStCosmoPars.npy'
# ==========================================================================
ellmax  = 7*Nside //2 -1    # We go all the way up to 3.5Nside - 1
ell     = np.arange(ellmax+1)
cl      = np.zeros((max_ID,N_bins,N_bins,ellmax+1))  

failed_ids = []  # Track which cosmologies failed
good_ids   = []
for k in range(max_ID):
    sim_serial_number = k+1
    print('Working on ID: ',sim_serial_number)
    try:
        GS    = GowerStConvergenceIA_ROMAN(sim_serial_number)
        kappa = GS.get_kappa_map()
        for i in range(N_bins):
            for j in range(i+1):
                cl_ij     = hp.anafast(kappa[i],kappa[j],lmax = ellmax) 
                cl[k,i,j] = cl_ij  
                cl[k,j,i] = cl_ij
        good_ids.append(sim_serial_number)
    except Exception as e:
        print(f'FAILED for ID {sim_serial_number}: {e}')
        failed_ids.append(sim_serial_number)
        cl[k,:,:,:] = np.nan  # Mark failed cosmology with NaNs
        continue
print('Saving...')
np.save(outpath+'noisy_cls_gowerst_fixed_mnu.npy',cl)
if failed_ids:
    print(f'\n  Warning: {len(failed_ids)} cosmologies failed: {failed_ids}')
    np.save(outpath+'failed_GWst_ids.npy', np.array(failed_ids))
    np.save(outpath+'success_GWst_ids.npy', np.array(good_ids))
else:
    print('\n All cosmologies computed successfully!')