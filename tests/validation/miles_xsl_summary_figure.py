"""
Summary figure: pyfsps reproduces alf's VCJ SSPs (via SPI/spigen), and where
MILES_XSL departs.

Each cell has absolute SSPs on top — alf (VCJ, black), pyfsps SPI (tomato),
pyfsps MILES_XSL (steelblue) — and the ratio to alf below (SPI/alf ~1 =
reproduction; MXL/alf = library difference).  MILES_XSL is built here
(spi_agb=True, native sigma=100, no extra smoothing).

Default (optical, 3600-11000 A): alf + pyfsps-SPI come from the committed
phase-2 baselines.

--nir (full 2.5 um): the VCJ .s100 models run to 24997 A (the alfalpha wrapper
only *slices* to 1.1 um), so alf is read straight from the .s100 Kroupa column
and pyfsps-SPI is rebuilt to its native 2.5 um.  Needs $ALFA_INFILES.  NIR-b
(>10000 A, dotted line) is quarantined pending Meng's sampling answer.

Run:
    cd ~/Software/pyfsps
    SPS_HOME=$HOME/Software/fsps ALFA_INFILES=$HOME/Software/alfalpha/infiles/ \
        .venv/bin/python tests/validation/miles_xsl_summary_figure.py [--nir]
"""
import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from pyfsps.speclib import MilesXslLibrary, SPILibrary
from pyfsps.ssp import build_ssp, SpecLibraries
from spi_alf_validate import smooth_spi        # SPI native -> 100 km/s

BASE = os.path.join(HERE, "baselines", "spi_alf")
OUT = os.path.join(HERE, "out", "miles_xsl")
AGES = [1.0, 3.0, 9.0, 13.5]
ZHS = [-1.0, 0.0, 0.25]
NORM_LO, NORM_HI = 4900.0, 5100.0
KROUPA_COL = 74                                  # VCJ .s100 Kroupa flux column (grids.py)
ZMAP = {-1.5: "m1.5", -1.0: "m1.0", -0.5: "m0.5", 0.0: "p0.0", 0.25: "p0.2"}


def tag(a, z):
    return f"t{a:04.1f}_Z{'p' if z >= 0 else 'm'}{abs(z):.2f}"


def norm(wave, spec):
    m = (wave >= NORM_LO) & (wave <= NORM_HI)
    return spec / np.median(spec[m])


def read_vcj_kroupa(a, z):
    """alf/VCJ Kroupa SSP straight from the .s100 file (full 3501-24997 A);
    matches the stored baseline alf to machine precision on 3600-11000 A."""
    infiles = os.environ.get("ALFA_INFILES",
                             os.path.expanduser("~/Software/alfalpha/infiles/"))
    fn = os.path.join(infiles, f"VCJ_v8_mcut0.08_t{a:04.1f}_Z{ZMAP[z]}"
                               ".ssp.imf_varydoublex.s100")
    d = np.loadtxt(fn, usecols=(0, KROUPA_COL))
    return d[:, 0], d[:, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--nir", action="store_true",
                    help="extend to the full 2.5 um (alf read from .s100, SPI rebuilt)")
    ap.add_argument("--dpi", type=int, default=300, help="output resolution (default 300)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    WHI = 25000.0 if args.nir else 11000.0
    CW = np.arange(3600.0, WHI + 1, 2.0) if args.nir else None

    mxl = MilesXslLibrary(); mlibs = SpecLibraries(mxl)
    mxl.assert_no_extra_smoothing(100.0)
    if args.nir:
        spi = SPILibrary(); slibs = SpecLibraries(spi)

    nrow, ncol = len(AGES), len(ZHS)
    fig = plt.figure(figsize=(4.8 * ncol, 3.3 * nrow))
    outer = fig.add_gridspec(nrow, ncol, hspace=0.32, wspace=0.22)

    for i, a in enumerate(AGES):
        for j, z in enumerate(ZHS):
            la = float(np.log10(a * 1e9))
            wm, sm_, _, _ = build_ssp(zh=z, log_age=la, lib=mxl, imf_name="kroupa",
                                      libs=mlibs, spi_agb=True)
            if args.nir:
                W = CW
                wv_alf, fl_alf = read_vcj_kroupa(a, z)
                alf_c = norm(W, np.interp(W, wv_alf, fl_alf))
                ws, ss, _, _ = build_ssp(zh=z, log_age=la, lib=spi, imf_name="kroupa",
                                         libs=slibs, spi_agb=True)
                wl, ssm = smooth_spi(ws, ss)
                spi_c = norm(W, np.interp(W, wl, ssm))
                mxl_c = norm(W, np.interp(W, wm, sm_ / wm**2))
            else:
                b = np.load(os.path.join(BASE, f"spi_alf_{tag(a, z)}.npz"))
                W, alf_c, spi_c = b["wave"], b["alf"], b["pyfsps_spi_agb"]
                mxl_c = norm(W, np.interp(W, wm, sm_ / wm**2))

            inner = outer[i, j].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.0)
            ax = fig.add_subplot(inner[0])
            axr = fig.add_subplot(inner[1], sharex=ax)
            ax.plot(W, alf_c, color="k", lw=0.8, label="alf (VCJ)")
            ax.plot(W, spi_c, color="tomato", lw=0.7, alpha=0.9, label="pyfsps SPI")
            ax.plot(W, mxl_c, color="steelblue", lw=0.7, alpha=0.9, label="pyfsps MILES_XSL")
            ax.set_ylim(bottom=0); ax.set_xlim(3600, WHI)
            ax.tick_params(labelbottom=False, labelsize=7)
            ax.set_title(f"{a:g} Gyr, [Z/H]={z:+.2f}", fontsize=9)
            axr.axhline(1, color="0.5", lw=0.6, ls="--")
            axr.plot(W, spi_c / alf_c, color="tomato", lw=0.6)
            axr.plot(W, mxl_c / alf_c, color="steelblue", lw=0.6)
            if args.nir:
                ax.axvline(10000, color="0.8", lw=0.6, ls=":")
                axr.axvline(10000, color="0.8", lw=0.6, ls=":")
                axr.set_ylim(0.85, 1.15)
            else:
                axr.set_ylim(0.9, 1.1)
            axr.set_xlim(3600, WHI); axr.tick_params(labelsize=7)
            if i == 0 and j == 0:
                ax.legend(fontsize=7, loc="lower center")
            if j == 0:
                ax.set_ylabel(r"$F_\lambda$ (norm)", fontsize=8)
                axr.set_ylabel("/ alf", fontsize=8)
            if i == nrow - 1:
                axr.set_xlabel(r"Wavelength (Å)", fontsize=8)
            else:
                axr.tick_params(labelbottom=False)

    if args.nir:
        sup = ("alf VCJ (black) vs pyfsps SPI (tomato) vs MILES_XSL (steelblue) to 2.5 µm\n"
               "top: median-normalized SSPs   bottom: ratio to alf "
               "(tomato = SPI reproduction; steelblue = MILES_XSL difference).  "
               "dotted = 1 µm (NIR-b quarantined)")
        out = os.path.join(OUT, "miles_xsl_summary_nir.png")
    else:
        sup = ("pyfsps reproduces alf's VCJ SSPs (SPI/spigen, tomato ≈ black), "
               "and MILES_XSL vs the same (steelblue)\n"
               "top: median-normalized SSPs   bottom: ratio to alf "
               "(tomato = SPI reproduction ~1%; steelblue = MILES_XSL difference)")
        out = os.path.join(OUT, "miles_xsl_summary.png")
    fig.suptitle(sup, fontsize=11, y=0.995)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"saved {out}  ({args.dpi} dpi)")


if __name__ == "__main__":
    main()
