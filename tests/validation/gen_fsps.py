"""
Ground-truth SSP generator using compiled python-fsps.
Runs INSIDE a specific FSPS build venv (its baked-in libraries decide the pair).

Usage:
    python gen_fsps.py <out.npz> '<json>'
where json = {"zmets": [int,...], "tages_gyr": [float,...]}

Writes per (zmet, tage): spectrum (Lsun/Hz, peraa=False), surviving stellar
mass, log10 Lbol; plus the wavelength grid, zlegend, and library tuple.
All confounds disabled: SSP only, no dust/nebular/IGM/smoothing.
"""
import sys, json
import numpy as np
import fsps

out_path = sys.argv[1]
job = json.loads(sys.argv[2])

sp = fsps.StellarPopulation(
    zcontinuous=0,          # use the exact zmet bin (no Z interpolation)
    sfh=0,                  # SSP
    imf_type=2,             # Kroupa (2001)
    dust1=0.0, dust2=0.0,   # no dust
    add_neb_emission=False,
    add_neb_continuum=False,
    nebemlineinspec=False,
)
libs = tuple(x.decode() if isinstance(x, bytes) else x for x in sp.libraries)
wave = sp.wavelengths

out = {"wave": wave, "zlegend": sp.zlegend, "libs": np.array(libs)}
for zmet in job["zmets"]:
    sp.params["zmet"] = int(zmet)
    for tage in job["tages_gyr"]:
        _, spec = sp.get_spectrum(tage=float(tage), peraa=False)  # Lsun/Hz
        key = f"z{int(zmet)}_t{float(tage):.6f}"
        out[key + "_spec"] = spec.astype(np.float64)
        out[key + "_mass"] = np.array([sp.stellar_mass], dtype=np.float64)
        out[key + "_lbol"] = np.array([sp.log_lbol], dtype=np.float64)

np.savez(out_path, **out)
print(f"[gen_fsps] {libs}  nwave={len(wave)}  "
      f"zmets={job['zmets']}  tages={job['tages_gyr']}  -> {out_path}")
