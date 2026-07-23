"""
Phase 2 correctness for the Padova-only lever tpagb_norm_type (0/1/2).
FSPS ground truth from the pdva_c3k build; pyfsps builds Padova+C3K SSPs.
Run with a python that has both fsps and pyfsps importable.
"""
import os, sys, json, subprocess
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
# SPS_HOME must be set in the environment (the package errors helpfully if not).
BUILDS = os.environ.get("PYFSPS_FSPS_BUILDS",
                        os.path.expanduser("~/Software/fsps_builds"))
FS_PY = os.path.join(BUILDS, "pdva_c3k", ".venv", "bin", "python")
OUT = "/tmp/fs_tpagb.npz"
LA = 8.5

# --- FSPS side (pdva_c3k venv): spectra for tpagb_norm_type 0/1/2, zmet=20 ---
gen = f'''
import numpy as np, fsps
out={{}}
for tnt in (0,1,2):
    sp=fsps.StellarPopulation(zcontinuous=0,sfh=0,imf_type=2,dust1=0,dust2=0,
        add_neb_emission=False,add_dust_emission=False,tpagb_norm_type=tnt)
    sp.params["zmet"]=20
    w,s=sp.get_spectrum(tage=10**{LA}/1e9,peraa=False)
    out["wave"]=w; out[f"t{{tnt}}"]=s; out[f"lb{{tnt}}"]=np.array([sp.log_lbol])
np.savez("{OUT}",**out); print("fsps tpagb done", sp.libraries)
'''
env = dict(os.environ)   # inherits the caller's SPS_HOME
r = subprocess.run([FS_PY, "-c", gen], capture_output=True, text=True, env=env)
print(r.stdout.strip());
if r.returncode: print(r.stderr); sys.exit(1)

# --- pyfsps side ---
from pyfsps.speclib import C3KLibrary
from pyfsps.isochrones import PadovaIsochrones
from pyfsps.getspec import SpecLibraries
from pyfsps.ssp import build_ssp
lib=C3KLibrary(); libs=SpecLibraries(lib); iso=PadovaIsochrones(); wave=lib.wave
f=np.load(OUT); assert np.allclose(wave, f["wave"])

def med(a,b,lo,hi):
    m=(wave>=lo)&(wave<=hi)&(b>0); r=np.abs(a[m]-b[m])/b[m]; return np.median(r),np.percentile(r,95)

print("="*76)
print(f"Padova+C3K lever tpagb_norm_type, [Z/H]=0, logAge {LA}")
print("  0=off, 1=Conroy&Gunn10 (shifts logl/logt), 2=VCJ14 (weights; DEFAULT)")
print("="*76)
for tnt in (0,1,2):
    _, py, ml, lb = build_ssp(zh=0.0, log_age=LA, lib=lib, imf_name='kroupa',
                              isoc=iso, libs=libs, tpagb_norm_type=tnt)
    fs = f[f"t{tnt}"]; lbfs = float(f[f"lb{tnt}"][0])
    m = med(py, fs, 3500, 9500)
    # change vs default (type 2) to confirm the lever is active
    act = med(fs, f["t2"], 3500, 9500)
    print(f"\n tpagb_norm_type={tnt}:  MATCH med={m[0]:.2e} p95={m[1]:.2e}   "
          f"(active vs type2: med={act[0]:.2e})")
print("\nDONE")
