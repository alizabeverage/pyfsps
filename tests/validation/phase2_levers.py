"""
Phase 2 per-lever correctness: set each MOD_GB lever to a NON-default value in
both pyfsps and FSPS and confirm the pyfsps change MATCHES FSPS (not merely
that it changes).  MIST+C3K here covers agb/dell/delt/redgb/pagb (all-isochrone
levers); tpagb_norm_type (Padova-only) is checked separately.

Run with a python that has both fsps and pyfsps importable.
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
# SPS_HOME must be set in the environment (the package errors helpfully if not).

import fsps
from pyfsps.speclib import C3KLibrary
from pyfsps.isochrones import MISTIsochrones
from pyfsps.getspec import SpecLibraries
from pyfsps.ssp import build_ssp

lib = C3KLibrary()
libs = SpecLibraries(lib)
isoc = MISTIsochrones()
wave = lib.wave

def fs_spec(tage, **lever):
    sp = fsps.StellarPopulation(zcontinuous=0, sfh=0, imf_type=2, dust1=0, dust2=0,
                                add_neb_emission=False, add_dust_emission=False, **lever)
    sp.params['zmet'] = 10
    _, s = sp.get_spectrum(tage=tage, peraa=False)
    return s, sp.log_lbol

def py_spec(log_age, **lever):
    _, s, ml, lb = build_ssp(zh=0.0, log_age=log_age, lib=lib, imf_name='kroupa',
                             isoc=isoc, libs=libs, **lever)
    return s, lb

def med(a, b, lo, hi):
    m = (wave >= lo) & (wave <= hi) & (b > 0)
    r = np.abs(a[m]-b[m])/b[m]; return np.median(r), np.percentile(r, 95)

# (name, log_age, fsps_kwargs, pyfsps_kwargs)  -- values chosen to be clearly active
tests = [
    ("agb=0.5   (phase-5 weight)",   8.5, dict(agb=0.5),   dict(agb=0.5)),
    ("dell=-0.3 (phase-5 logl)",     8.5, dict(dell=-0.3), dict(dell=-0.3)),
    ("delt=0.03 (phase-5 logt)",     8.5, dict(delt=0.03), dict(delt=0.03)),
    ("redgb=0.7 (phase 2/3/4/5 wt)", 9.0, dict(redgb=0.7), dict(redgb=0.7)),
    ("pagb=3.0  (phase-6 weight)",   8.0, dict(pagb=3.0),  dict(pagb=3.0)),
]

print("="*80)
print("Phase 2 lever correctness (MIST+C3K).  'match' = pyfsps(lever) vs FSPS(lever);")
print("'active' = how much the lever moves the spectrum vs default (sanity that it does something).")
print("="*80)
for name, la, fkw, pkw in tests:
    tage = 10**la/1e9
    fs_def, lbdef = fs_spec(tage)
    fs_lev, lblev = fs_spec(tage, **fkw)
    py_lev, pylb  = py_spec(la, **pkw)
    mmatch = med(py_lev, fs_lev, 3500, 9500)
    active = med(fs_lev, fs_def, 3500, 9500)     # change vs default (FSPS side)
    print(f"\n{name} @ logAge {la}")
    print(f"   MATCH  pyfsps-vs-FSPS: med={mmatch[0]:.2e}  p95={mmatch[1]:.2e}   "
          f"dlogLbol(py-fs)={pylb-lblev:+.4f}")
    print(f"   active (lever vs default, FSPS): med={active[0]:.2e}  p95={active[1]:.2e}")

print("\nDONE")
