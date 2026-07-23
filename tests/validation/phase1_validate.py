"""
Phase 1 downstream-feature validation vs python-fsps (MIST + C3K build).

Strategy: validate each OPERATOR by applying the pyfsps version to FSPS's own
base spectrum and comparing to FSPS with the feature enabled — this isolates
the operator from any residual SSP-core difference.

Run with a python that has both fsps and pyfsps importable.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import fsps
import pyfsps.postprocess as pp
import pyfsps.masses as ms
from pyfsps.csp import build_tabular_sfh

# SPS_HOME must be set in the environment (the package errors helpfully if not).

RESULTS = []
def rec(name, val, thr):
    ok = val < thr
    RESULTS.append((name, val, thr, ok))
    return ok

def band(a, b, wave, lo, hi):
    m = (wave >= lo) & (wave <= hi) & np.isfinite(a) & np.isfinite(b) & (b != 0)
    r = np.abs(a[m] - b[m]) / np.abs(b[m])
    return np.median(r), np.percentile(r, 95), np.max(r)

def line(name, med, p95, mx, thr=1e-3):
    print(f"  {name:52s} med={med:8.2e}  p95={p95:8.2e}  max={mx:8.2e}")
    rec(name, med, thr)

IMF = 2  # Kroupa
def new_sp(**kw):
    kw.setdefault("add_neb_emission", False)
    kw.setdefault("add_dust_emission", False)
    kw.setdefault("sfh", 0)
    return fsps.StellarPopulation(zcontinuous=0, imf_type=IMF, **kw)

print("="*72); print("Phase 1 operator validations (pyfsps op on FSPS base vs FSPS feature)")
print("="*72)

# base SSPs (features off)
sp = new_sp()
sp.params['zmet'] = 10
wave, base_old = sp.get_spectrum(tage=10**9.5/1e9, peraa=False)   # old (>dust_tesc)
_,    base_yng = sp.get_spectrum(tage=10**6.7/1e9, peraa=False)   # young (<dust_tesc)

# ---- 1a velocity broadening ----
print("\n[1a] Velocity broadening (smooth_velocity, sigma_smooth)")
for sig in (100.0, 200.0, 350.0):
    sp2 = new_sp(smooth_velocity=True, sigma_smooth=sig)
    sp2.params['zmet'] = 10
    _, fs_sm = sp2.get_spectrum(tage=10**9.5/1e9, peraa=False)
    py_sm = pp.smooth_velocity(wave, base_old, sig, min_wave=1e3, max_wave=1e4)
    line(f"sigma={sig:.0f} km/s (3500-9500 A)", *band(py_sm, fs_sm, wave, 3500, 9500))

# ---- 1b dust attenuation ----
print("\n[1b] Dust attenuation (attn only; add_dust_emission off both sides)")
# old SSP, Calzetti diffuse
sp2 = new_sp(dust_type=2, dust1=0.0, dust2=0.5); sp2.params['zmet']=10
_, fs = sp2.get_spectrum(tage=10**9.5/1e9, peraa=False)
py = pp.apply_dust_ssp(wave, base_old, 9.5, dust_tesc=7.0, dust_type=2, dust2=0.5)
line("Calzetti dust2=0.5, old SSP (3500-9500)", *band(py, fs, wave, 3500, 9500))
# old SSP, power-law
sp2 = new_sp(dust_type=0, dust1=0.0, dust2=0.7, dust_index=-0.7); sp2.params['zmet']=10
_, fs = sp2.get_spectrum(tage=10**9.5/1e9, peraa=False)
py = pp.apply_dust_ssp(wave, base_old, 9.5, dust_type=0, dust2=0.7, dust_index=-0.7)
line("power-law dust2=0.7 idx=-0.7, old (3500-9500)", *band(py, fs, wave, 3500, 9500))
# CCM89 MW
sp2 = new_sp(dust_type=1, dust1=0.0, dust2=0.5, mwr=3.1, uvb=1.0); sp2.params['zmet']=10
_, fs = sp2.get_spectrum(tage=10**9.5/1e9, peraa=False)
py = pp.apply_dust_ssp(wave, base_old, 9.5, dust_type=1, dust2=0.5, mwr=3.1, uvb=1.0)
line("CCM89 MW dust2=0.5, old (2000-9500)", *band(py, fs, wave, 2000, 9500))
# young SSP: two-component CF00 (dust1 birth cloud + dust2 diffuse)
sp2 = new_sp(dust_type=0, dust1=1.0, dust2=0.3, dust1_index=-1.0, dust_index=-0.7)
sp2.params['zmet']=10
_, fs = sp2.get_spectrum(tage=10**6.7/1e9, peraa=False)
py = pp.apply_dust_ssp(wave, base_yng, 6.7, dust_tesc=7.0, dust_type=0,
                       dust1=1.0, dust2=0.3, dust1_index=-1.0, dust_index=-0.7)
line("CF00 dust1=1.0 dust2=0.3, young SSP (3500-9500)", *band(py, fs, wave, 3500, 9500))

# ---- 1c IGM ----
print("\n[1c] IGM absorption (Madau 1995)")
for z in (2.0, 3.0, 4.0):
    sp2 = new_sp(add_igm_absorption=True, zred=z, igm_factor=1.0); sp2.params['zmet']=10
    _, fs = sp2.get_spectrum(tage=10**9.5/1e9, peraa=False)
    py = pp.apply_igm(wave, base_old, z, igm_factor=1.0)
    line(f"zred={z} (rest 700-1300 A)", *band(py, fs, wave, 700, 1300))

# ---- 1e remnants (SSP) ----
print("\n[1e] Stellar remnants — SSP mass bookkeeping")
from pyfsps.isochrones import MISTIsochrones
isoc = MISTIsochrones()
for la in (8.5, 9.5, 10.0):
    tage = 10**la/1e9
    spL = new_sp(add_stellar_remnants=False); spL.params['zmet']=10
    spL.get_spectrum(tage=tage); m_living_fs = spL.stellar_mass
    spT = new_sp(add_stellar_remnants=True); spT.params['zmet']=10
    spT.get_spectrum(tage=tage); m_total_fs = spT.stellar_mass
    mm = ms.ssp_masses(0.0, la, isoc, "kroupa")
    print(f"  logAge={la}: M_living py={mm['living']:.4f} fs={m_living_fs:.4f} "
          f"(d={abs(mm['living']-m_living_fs):.1e}) | "
          f"M_total py={mm['total']:.4f} fs={m_total_fs:.4f} "
          f"(d={abs(mm['total']-m_total_fs):.1e})  remnant={mm['remnant']:.4f}")
    rec(f"remnants M_living logAge={la}", abs(mm['living']-m_living_fs), 1e-3)
    rec(f"remnants M_total  logAge={la}", abs(mm['total']-m_total_fs), 1e-3)

# ---- 1d tabular SFH (end-to-end: spectrum + masses) ----
print("\n[1d] Tabular SFH (FSPS set_tabular_sfh vs pyfsps build_tabular_sfh)")
# a simple 3-bin continuity-style SFH: age of universe [Gyr], SFR [Msun/yr]
univ_age = np.array([0.1, 2.0, 5.0, 8.0, 13.0])
sfr      = np.array([1.0, 3.0, 2.0, 0.5, 0.2])
t_obs    = 13.0
# FSPS
spt = new_sp(sfh=3, add_stellar_remnants=True); spt.params['zmet']=10
spt.set_tabular_sfh(univ_age, sfr)
wv_fs, spec_fs = spt.get_spectrum(tage=t_obs, peraa=False)
m_total_fs = spt.stellar_mass
spt2 = new_sp(sfh=3, add_stellar_remnants=False); spt2.params['zmet']=10
spt2.set_tabular_sfh(univ_age, sfr); spt2.get_spectrum(tage=t_obs); m_living_fs = spt2.stellar_mass
# formed mass
formed_fs = float(np.trapezoid(sfr, univ_age*1e9))
# pyfsps: build native SSP grid + masses, then integrate
from pyfsps.ssp import build_ssp_grid
from pyfsps.speclib import C3KLibrary
lib = C3KLibrary()
w_py, specs, ages, mliv, lbol = build_ssp_grid(zh=0.0, lib=lib, imf_name='kroupa',
                                               isoc=isoc, log_age_min=5.5, log_age_max=10.2)
_, mliv2, mrem = ms.native_ssp_masses(0.0, isoc, 'kroupa')
mrem_on_grid = np.interp(ages, np.array(sorted(isoc.read_isochrone_file(0.0).keys())), mrem)
res = build_tabular_sfh(univ_age, sfr, w_py, specs, ages, mliv, mrem_on_grid, t_obs_gyr=t_obs)
print(f"  mass_formed:  py={res['mass_formed']:.4e}  fs={formed_fs:.4e}")
print(f"  mass_living:  py={res['mass_living']:.4e}  fs={m_living_fs:.4e}")
print(f"  mass_total:   py={res['mass_total']:.4e}  fs={m_total_fs:.4e}")
rec("tabular mass_living rel", abs(res['mass_living']-m_living_fs)/m_living_fs, 1e-2)
rec("tabular mass_total rel",  abs(res['mass_total']-m_total_fs)/m_total_fs, 1e-2)
line("tabular CSP spectrum (3500-9500 A)",
     *band(res['spec'], spec_fs, wv_fs, 3500, 9500), thr=1e-2)

# ---- verdict ----
print("\n" + "="*72)
npass = sum(1 for _, _, _, ok in RESULTS if ok)
for name, val, thr, ok in RESULTS:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:52s} {val:.2e} < {thr:.0e}")
overall = "PASS" if npass == len(RESULTS) else "FAIL"
print(f"\nPHASE1 OVERALL: {overall}  ({npass}/{len(RESULTS)} checks passed)")
print("DONE")
