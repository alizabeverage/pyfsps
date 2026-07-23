"""
pyfsps quickstart — build an SSP, a tabular-SFH CSP, apply observational
post-processing, and report masses.  Needs only $SPS_HOME set and the deps in
requirements.txt.  Run from anywhere:  python examples/quickstart.py
"""
import os, sys
import numpy as np

# make the flat pyfsps modules importable regardless of where this is run
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyfsps.speclib import C3KLibrary
from pyfsps.isochrones import MISTIsochrones
from pyfsps.ssp import build_ssp, build_ssp_grid
from pyfsps.csp import build_tabular_sfh
from pyfsps.masses import ssp_masses, native_ssp_masses
import pyfsps.postprocess as pp

lib  = C3KLibrary()
isoc = MISTIsochrones()

# 1) one SSP: solar, 3.16 Gyr, Kroupa
wave, spec, m_living, lbol = build_ssp(zh=0.0, log_age=9.5, lib=lib, isoc=isoc)
print(f"[SSP]  logLbol={lbol:.3f}  M_living={m_living:.3f}  nwave={len(wave)}")

# 2) full mass bookkeeping for that SSP
mm = ssp_masses(0.0, 9.5, isoc)
print(f"[mass] formed={mm['formed']:.3f}  living={mm['living']:.3f}  "
      f"remnant={mm['remnant']:.3f}  total={mm['total']:.3f}")

# 3) tabular-SFH CSP (Prospector-style): universe age [Gyr], SFR [Msun/yr]
_, specs, ages, mliv, _ = build_ssp_grid(zh=0.0, lib=lib, isoc=isoc,
                                         log_age_min=6.5, log_age_max=10.2)
_, _, mrem = native_ssp_masses(0.0, isoc)
grid_ages = np.array(sorted(isoc.read_isochrone_file(0.0).keys()))
mrem_grid = np.interp(ages, grid_ages, mrem)
univ_age = np.array([0.1, 3.0, 7.0, 13.0]); sfr = np.array([1.0, 4.0, 1.0, 0.3])
csp = build_tabular_sfh(univ_age, sfr, wave, specs, ages, mliv, mrem_grid, t_obs_gyr=13.0)
print(f"[CSP]  mass_formed={csp['mass_formed']:.3e}  living={csp['mass_living']:.3e}  "
      f"total={csp['mass_total']:.3e}  SFR_now={csp['sfr_now']:.2f}")

# 4) observational post-processing on the CSP: broaden -> dust -> redshift
sig_lib = pp.library_sigma_kms("c3k", wave)                 # library resolution
sig     = np.sqrt(np.clip(200.0**2 - np.nan_to_num(sig_lib)**2, 0, None))
sm      = pp.smooth_velocity(wave, csp['spec'], 200.0)      # FSPS-matching path
sm_phys = np.array([pp.smooth_velocity(wave, csp['spec'], float(np.nanmedian(sig)))][0])
dusty   = pp.apply_dust_ssp(wave, sm, 10.0, dust_type=2, dust2=0.3)   # Calzetti
w_obs, f_obs = pp.to_observed_frame(wave, pp.apply_igm(wave, dusty, 1.0), zred=1.0)
print(f"[obs]  broadened+dust+IGM+redshift -> obs wave {w_obs[0]:.0f}-{w_obs[-1]:.0f} A, "
      f"peak f_nu={np.nanmax(f_obs):.2e}")

print("\nQUICKSTART OK")
