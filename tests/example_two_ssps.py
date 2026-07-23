"""
Minimal example: build one MIST SSP and one Padova SSP with the same
spectral library (C3K) and compare.

Run:
    python tests/example_two_ssps.py
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyfsps.speclib import C3KLibrary
from pyfsps.isochrones import MISTIsochrones, PadovaIsochrones
from pyfsps.ssp import build_ssp

ZH, LOGAGE, IMF = 0.0, 9.5, "kroupa"   # solar, ~3 Gyr, Kroupa

lib = C3KLibrary()   # one library, shared by both isochrone sets

# --- MIST (default) ---
wave, spec_mist, ml_m, lb_m = build_ssp(
    zh=ZH, log_age=LOGAGE, lib=lib, imf_name=IMF, isoc=MISTIsochrones())

# --- Padova (isoc= object, exactly like choosing a spectral library) ---
_, spec_pad, ml_p, lb_p = build_ssp(
    zh=ZH, log_age=LOGAGE, lib=lib, imf_name=IMF, isoc=PadovaIsochrones())

print(f"\nMIST   : M_living={ml_m:.3f}  log Lbol={lb_m:.3f}")
print(f"Padova : M_living={ml_p:.3f}  log Lbol={lb_p:.3f}")

opt = (wave >= 3500) & (wave <= 10000)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(wave[opt], spec_mist[opt], lw=0.7, label="MIST")
ax.plot(wave[opt], spec_pad[opt],  lw=0.7, label="Padova (Padova2007)")
ax.set_xlabel("Wavelength [Å]")
ax.set_ylabel(r"$L_\nu$ [$L_\odot$/Hz/$M_\odot$]")
ax.set_title(f"SSP [Z/H]={ZH}, log(age)={LOGAGE}, {IMF} — C3K")
ax.legend()
ax.set_ylim(bottom=0)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_two_ssps.png")
fig.savefig(out, dpi=150)
print(f"saved {out}")
