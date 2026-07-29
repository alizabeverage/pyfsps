"""
Summary figure: pyfsps reproduces alf's VCJ SSPs (via SPI/spigen), and where
MILES_XSL departs.

One multipanel figure over a grid of (age, [Z/H]).  Each cell has two stacked
axes:
  top      absolute SSPs, median-normalized 4900-5100 A: alf (VCJ, black),
           pyfsps SPI (reproduction, tomato), pyfsps MILES_XSL (steelblue).
  bottom   residual vs alf: SPI/alf (tomato, ~1 = reproduction) and
           MXL/alf (steelblue, the library difference).

alf + pyfsps-SPI come from the committed phase-2 baselines; MILES_XSL is built
here (spi_agb=True, native sigma=100, no extra smoothing).

Run:
    cd ~/Software/pyfsps
    SPS_HOME=$HOME/Software/fsps .venv/bin/python \
        tests/validation/miles_xsl_summary_figure.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from pyfsps.speclib import MilesXslLibrary
from pyfsps.ssp import build_ssp, SpecLibraries

BASE = os.path.join(HERE, "baselines", "spi_alf")
OUT = os.path.join(HERE, "out", "miles_xsl")
AGES = [1.0, 3.0, 9.0, 13.5]
ZHS = [-1.0, 0.0, 0.25]
WLO, WHI = 3600.0, 11000.0
NORM_LO, NORM_HI = 4900.0, 5100.0


def tag(a, z):
    return f"t{a:04.1f}_Z{'p' if z >= 0 else 'm'}{abs(z):.2f}"


def norm(wave, spec):
    m = (wave >= NORM_LO) & (wave <= NORM_HI)
    return spec / np.median(spec[m])


def main():
    os.makedirs(OUT, exist_ok=True)
    mxl = MilesXslLibrary()
    mxl.assert_no_extra_smoothing(100.0)
    libs = SpecLibraries(mxl)

    nrow, ncol = len(AGES), len(ZHS)
    fig = plt.figure(figsize=(4.6 * ncol, 3.3 * nrow))
    outer = fig.add_gridspec(nrow, ncol, hspace=0.32, wspace=0.22)

    for i, a in enumerate(AGES):
        for j, z in enumerate(ZHS):
            b = np.load(os.path.join(BASE, f"spi_alf_{tag(a, z)}.npz"))
            wave, alf, spi = b["wave"], b["alf"], b["pyfsps_spi_agb"]
            w, s, _, _ = build_ssp(zh=z, log_age=float(np.log10(a*1e9)), lib=mxl,
                                   imf_name="kroupa", libs=libs, spi_agb=True)
            mxl_n = norm(wave, np.interp(wave, w, s / w**2))

            inner = outer[i, j].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.0)
            ax = fig.add_subplot(inner[0])
            axr = fig.add_subplot(inner[1], sharex=ax)
            ax.plot(wave, alf, color="k", lw=0.8, label="alf (VCJ)")
            ax.plot(wave, spi, color="tomato", lw=0.7, alpha=0.9, label="pyfsps SPI")
            ax.plot(wave, mxl_n, color="steelblue", lw=0.7, alpha=0.9, label="pyfsps MILES_XSL")
            ax.set_ylim(bottom=0); ax.set_xlim(WLO, WHI)
            ax.tick_params(labelbottom=False, labelsize=7)
            ax.set_title(f"{a:g} Gyr, [Z/H]={z:+.2f}", fontsize=9)
            if i == 0 and j == 0:
                ax.legend(fontsize=7, loc="lower center")

            axr.axhline(1, color="0.5", lw=0.6, ls="--")
            axr.plot(wave, spi / alf, color="tomato", lw=0.6)
            axr.plot(wave, mxl_n / alf, color="steelblue", lw=0.6)
            axr.set_ylim(0.9, 1.1); axr.set_xlim(WLO, WHI)
            axr.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel(r"$F_\lambda$ (norm)", fontsize=8)
                axr.set_ylabel("/ alf", fontsize=8)
            if i == nrow - 1:
                axr.set_xlabel(r"Wavelength (Å)", fontsize=8)
            else:
                axr.tick_params(labelbottom=False)

    fig.suptitle("pyfsps reproduces alf's VCJ SSPs (SPI/spigen, tomato ≈ black), "
                 "and MILES_XSL vs the same (steelblue)\n"
                 "top: median-normalized SSPs   bottom: ratio to alf "
                 "(tomato = SPI reproduction ~1%; steelblue = MILES_XSL difference)",
                 fontsize=11, y=0.995)
    p = os.path.join(OUT, "miles_xsl_summary.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    print(f"saved {p}")


if __name__ == "__main__":
    main()
