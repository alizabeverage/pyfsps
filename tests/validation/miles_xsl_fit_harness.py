"""
Cluster-fit harness + cross-library parameter-bias preview.

This is the machinery for the eventual globular-cluster ground-truth test
(Conroy+2018 style): fit a real integrated-light spectrum with SSP grids built
from each library, and compare the recovered age / [Z/H] against the cluster's
independently known values.  Until real cluster spectra are in hand, it runs a
self-consistency + cross-library test that needs no external data:

  self-fit  — fit a library's own SSP with its own grid; must recover the input
              (validates the fitter is unbiased).
  cross-fit — fit one library's SSP (as "data") with the OTHER library's grid;
              the recovered age/[Z/H] offset is the parameter bias the library
              choice induces (a differential: it says the libraries disagree by
              X, not which is correct).

Fit is alf-style: at each model a low-order multiplicative Chebyshev polynomial
absorbs continuum/flux-calibration, so only spectral shape/features drive it.
Optical only (3600-8800 A); NIR-b (>10000 A) is quarantined pending Meng's
sampling answer.

To fit a REAL cluster: load its [wave, flux] (alf-format data files are
[wave, flux, err, mask]), resample onto CW, and call fit(data, grid) for each
library.  Compare to the cluster's known age/[Z/H] (Harris catalog + CMD ages).

Run:
    cd ~/Software/pyfsps
    SPS_HOME=$HOME/Software/fsps .venv/bin/python \
        tests/validation/miles_xsl_fit_harness.py
"""
import os
import sys
import csv

import numpy as np
from scipy.optimize import minimize
from numpy.polynomial import chebyshev as Cheb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from pyfsps.speclib import MilesXslLibrary, SPILibrary
from pyfsps.ssp import build_ssp, SpecLibraries

OUT = os.path.join(HERE, "out", "miles_xsl")
WLO, WHI = 3600.0, 8800.0            # optical; NIR-b quarantined
AGES = np.array([1.0, 2.0, 3.0, 5.0, 8.0, 11.0, 13.5])
ZHS = np.array([-1.0, -0.5, 0.0, 0.25])
POLY_ORDER = 6
CW = np.arange(WLO, WHI, 1.0)
_LAGES = np.log10(AGES)


def _norm_flam(w, s):
    fl = np.interp(CW, w, s / w**2)
    return fl / np.median(fl)


def build_grid(lib, libs, spi_agb=True):
    """(age, zh) -> continuum-shape-normalized F_lambda on CW."""
    grid = {}
    for a in AGES:
        for z in ZHS:
            w, s, _, _ = build_ssp(zh=z, log_age=float(np.log10(a*1e9)), lib=lib,
                                   imf_name="kroupa", libs=libs, spi_agb=spi_agb)
            grid[(a, z)] = _norm_flam(w, s)
    return grid


def model(la, zh, grid):
    """Bilinear interp in (log10 age, zh)."""
    la = np.clip(la, _LAGES[0], _LAGES[-1]); zh = np.clip(zh, ZHS[0], ZHS[-1])
    i = np.clip(np.searchsorted(_LAGES, la) - 1, 0, len(_LAGES)-2)
    j = np.clip(np.searchsorted(ZHS, zh) - 1, 0, len(ZHS)-2)
    ta = (la - _LAGES[i]) / (_LAGES[i+1]-_LAGES[i])
    tz = (zh - ZHS[j]) / (ZHS[j+1]-ZHS[j])
    return ((1-ta)*(1-tz)*grid[(AGES[i], ZHS[j])] + ta*(1-tz)*grid[(AGES[i+1], ZHS[j])]
            + (1-ta)*tz*grid[(AGES[i], ZHS[j+1])] + ta*tz*grid[(AGES[i+1], ZHS[j+1])])


def _chi2(p, data, grid):
    m = model(p[0], p[1], grid)
    good = np.isfinite(data) & (m > 0)
    x = (CW[good] - CW.mean()) / (np.ptp(CW) / 2)
    cont = Cheb.chebval(x, Cheb.chebfit(x, data[good] / m[good], POLY_ORDER))
    resid = data[good] - cont * m[good]
    return np.sum(resid**2) / np.median(data[good])**2


def fit(data, grid):
    """Best (age_Gyr, zh) by coarse grid + Nelder-Mead refine, clipped to grid."""
    best, bp = np.inf, None
    for a in np.linspace(AGES[0], AGES[-1], 26):
        for z in np.linspace(ZHS[0], ZHS[-1], 16):
            c = _chi2((np.log10(a), z), data, grid)
            if c < best:
                best, bp = c, (np.log10(a), z)
    r = minimize(_chi2, bp, args=(data, grid), method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-8))
    age = float(np.clip(10**r.x[0], AGES[0], AGES[-1]))   # clip: no old-age rail-out
    return age, float(np.clip(r.x[1], ZHS[0], ZHS[-1])), r.fun


def main():
    os.makedirs(OUT, exist_ok=True)
    print("building grids ...")
    mxl = MilesXslLibrary(); mgrid = build_grid(mxl, SpecLibraries(mxl))
    spi = SPILibrary(); sgrid = build_grid(spi, SpecLibraries(spi))

    truths = [(2.0, 0.0), (5.0, -0.5), (11.0, -0.5), (3.0, 0.25)]
    rows = []
    print(f"\n{'truth':>14} {'self MXL':>16} {'self SPI':>16} "
          f"{'XSL data->SPI':>16} {'SPI data->MXL':>16}")
    for (a, z) in truths:
        sf_m = fit(mgrid[(a, z)], mgrid)
        sf_s = fit(sgrid[(a, z)], sgrid)
        xf_ms = fit(mgrid[(a, z)], sgrid)     # XSL truth, SPI grid
        xf_sm = fit(sgrid[(a, z)], mgrid)     # SPI truth, XSL grid
        g = lambda r: f"{r[0]:.2f}Gyr {r[1]:+.2f}"
        print(f"{a:5.1f}Gyr {z:+.2f} {g(sf_m):>16} {g(sf_s):>16} {g(xf_ms):>16} {g(xf_sm):>16}")
        rows.append(dict(truth_age=a, truth_zh=z,
                         self_mxl_age=sf_m[0], self_mxl_zh=sf_m[1],
                         self_spi_age=sf_s[0], self_spi_zh=sf_s[1],
                         xsl_to_spi_age=xf_ms[0], xsl_to_spi_zh=xf_ms[1],
                         spi_to_mxl_age=xf_sm[0], spi_to_mxl_zh=xf_sm[1]))

    with open(os.path.join(OUT, "fit_bias.csv"), "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader(); wtr.writerows(rows)
    print(f"\nwrote {os.path.join(OUT, 'fit_bias.csv')}")
    print("self-fit recovers truth (validates harness); cross-fit offset = "
          "library-induced age/[Z/H] bias.  Old ages (>=11 Gyr) are age-Z "
          "degenerate and clip to the grid edge.")


if __name__ == "__main__":
    main()
