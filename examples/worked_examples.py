"""
pyfsps worked examples — runnable end to end.

    python examples/worked_examples.py

Covers: build an SSP; apply velocity broadening + dust + redshift; ingest a
Prospector-style tabular SFH; read all four mass quantities; and pull a TP-AGB
lever to see its effect.  Needs $SPS_HOME set and (for the redshift step) the
optional 'astropy' dependency.  See pyfsps.reference for the full lever table.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyfsps

lib  = pyfsps.C3KLibrary()
isoc = pyfsps.MISTIsochrones()


def opt_median(a, b, wave, lo=3500, hi=7500):
    m = (wave >= lo) & (wave <= hi) & (b > 0)
    return np.median(np.abs(a[m] - b[m]) / b[m])


# ---------------------------------------------------------------------------
print("\n[1] Build one SSP  (solar, ~3 Gyr, Kroupa)")
wave, spec, m_living, lbol = pyfsps.build_ssp(zh=0.0, log_age=9.5, lib=lib, isoc=isoc)
print(f"    L_nu [Lsun/Hz/Msun-formed]; logLbol={lbol:.3f}  M_living={m_living:.3f}")

# ---------------------------------------------------------------------------
print("\n[2] Full mass bookkeeping for that SSP")
mm = pyfsps.ssp_masses(0.0, 9.5, isoc)
print(f"    formed={mm['formed']:.3f}  living={mm['living']:.3f}  "
      f"remnant={mm['remnant']:.3f}  total={mm['total']:.3f}")

# ---------------------------------------------------------------------------
print("\n[3] Observational post-processing: broaden -> dust -> redshift")
# (B) PHYSICAL broadening path: subtract the library resolution first
sig_lib = np.nanmedian(pyfsps.library_sigma_kms("c3k", wave))
sig     = np.sqrt(max(200.0**2 - sig_lib**2, 0.0))
broad   = pyfsps.smooth_velocity(wave, spec, sig)              # -> sigma_v = 200 km/s
dusty   = pyfsps.apply_dust_ssp(wave, broad, 9.5,
                                dust_type=2, dust2=0.3)         # Calzetti, tau_V=0.3
attn    = pyfsps.apply_igm(wave, dusty, zred=1.0)              # Madau IGM
try:
    w_obs, f_obs = pyfsps.to_observed_frame(wave, attn, zred=1.0)
    print(f"    observed frame: {w_obs[0]:.0f}-{w_obs[-1]:.0f} A, "
          f"peak f_nu={np.nanmax(f_obs):.2e} Lsun/Hz/cm^2")
except ImportError:
    print("    (redshift dimming skipped — install the 'astropy' extra)")

# ---------------------------------------------------------------------------
print("\n[4] Prospector-style tabular SFH -> composite + all four masses")
grid_wave, specs, ages, mliv, _ = pyfsps.build_ssp_grid(
    zh=0.0, lib=lib, isoc=isoc, log_age_min=6.5, log_age_max=10.2)
_, _, mrem = pyfsps.native_ssp_masses(0.0, isoc)
grid_ages  = np.array(sorted(isoc.read_isochrone_file(0.0).keys()))
mrem_grid  = np.interp(ages, grid_ages, mrem)
# continuity-style SFH: universe age [Gyr], SFR [Msun/yr]
univ_age = np.array([0.1, 3.0, 7.0, 13.0]); sfr = np.array([1.0, 4.0, 1.0, 0.3])
csp = pyfsps.build_tabular_sfh(univ_age, sfr, grid_wave, specs, ages, mliv,
                               mrem_grid, t_obs_gyr=13.0)
print(f"    mass_formed ={csp['mass_formed']:.3e}")
print(f"    mass_living ={csp['mass_living']:.3e}")
print(f"    mass_remnant={csp['mass_remnant']:.3e}")
print(f"    mass_total  ={csp['mass_total']:.3e}   SFR_now={csp['sfr_now']:.2f}")

# ---------------------------------------------------------------------------
print("\n[5] Pull a TP-AGB lever (CORE) and measure the effect")
# default SSP vs agb=0.5 (halve the TP-AGB weight) at an AGB-rich age.
# TP-AGB dominates the near-IR, so the effect is much clearer there than in
# the optical.
_, s_def, _, lb_def = pyfsps.build_ssp(zh=0.0, log_age=8.5, lib=lib, isoc=isoc)
_, s_agb, _, lb_agb = pyfsps.build_ssp(zh=0.0, log_age=8.5, lib=lib, isoc=isoc, agb=0.5)
d_opt = opt_median(s_agb, s_def, wave, 3500, 7500)
d_nir = opt_median(s_agb, s_def, wave, 7500, 25000)
print(f"    agb=0.5 vs default at logAge 8.5: median change  optical={d_opt:.2%}  "
      f"NIR={d_nir:.2%}   dlogLbol={lb_agb - lb_def:+.3f}")
print("    (a CORE change: the SSP itself moves, so it no longer matches FSPS-default)")

print("\nWORKED EXAMPLES OK")
