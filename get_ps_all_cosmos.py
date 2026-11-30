import numpy as np 
import pyccl as ccl 
# ========== SPECIFY HERE! =================================================
N_bins         = 6    # Set to 4, the # of desy3 zbins
Nside          = 256  # Fixed to karmma default 
max_ID         = 192  # Last GWSt ID w/ mnu = 0.06
nz_path        = '/spiff/ivanespinoza/KaRMMa_data/source_distributions/roman/medium_tier/'
outpath        = '/spiff/ivanespinoza/KaRMMa_data/training_data/roman/'
cosmology_path = '/spiff/ssarnabo/GowerStSims/IvanData/GowerStCosmoPars.npy'
# ==========================================================================
# The cosmo array has shape (Nsims,7), with 
# (Omega_m, sigma8, w, omegab, h, ns)
ellmax  = 7*Nside //2 -1    # We go all the way up to 3.5Nside - 1
ell     = np.arange(ellmax+1)
n_z     = [np.load(nz_path+'/source_bin%d.npy'%(i+1)) for i in range(N_bins)]
cosmo   = np.load(cosmology_path) 
cl      = np.zeros((max_ID,N_bins,N_bins,ellmax+1))  

failed_ids = []  # Track which cosmologies failed

for k in range(max_ID):
    print('Working on ID: ',k + 1)
    try:
        Omega_m           = cosmo[k,0]
        sigma_8           = cosmo[k,1]
        w                 = cosmo[k,2]
        h                 = cosmo[k,4]
        Omega_b           = cosmo[k,3] / h / h
        ns                = cosmo[k,5]
        mnu               = cosmo[k,6]
        cosmology = ccl.Cosmology(Omega_c=Omega_m-Omega_b, Omega_b=Omega_b,
                        h=h, n_s=ns, sigma8=sigma_8,w0=w,m_nu=mnu)
        for i in range(N_bins):
            for j in range(i+1):
                tracer_i    = ccl.WeakLensingTracer(cosmology, dndz=(n_z[i][0], n_z[i][1]))
                tracer_j    = ccl.WeakLensingTracer(cosmology, dndz=(n_z[j][0], n_z[j][1]))
                cl_ij       = ccl.angular_cl(cosmology, tracer_i, tracer_j, ell)
                cl[k,i,j]   = cl_ij  
                cl[k,j,i]   = cl_ij
    except Exception as e:
        print(f'FAILED for ID {k+1}: {e}')
        failed_ids.append(k)
        cl[k,:,:,:] = np.nan  # Mark failed cosmology with NaNs
        continue

save_cosmos       = cosmo[:max_ID,:6].copy()      # We don't want the neutrino masses, they all eq 0.06
save_cosmos[:,1] *= np.sqrt(save_cosmos[:,0]/0.3) # We want our td in terms of S8 not sigma8
print('Saving...')
np.save(outpath+'ccl_cls_gowerst_cosmologies_fixed_mnu.npy',cl)
np.save(outpath+'cosmologies_gowerst_cosmologies_fixed_mnu.npy',save_cosmos)
if failed_ids:
    print(f'\n  Warning: {len(failed_ids)} cosmologies failed: {failed_ids}')
    np.save(outpath+'failed_cosmology_ids.npy', np.array(failed_ids))
else:
    print('\n All cosmologies computed successfully!')