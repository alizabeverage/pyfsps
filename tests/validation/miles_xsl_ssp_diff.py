"""
MILES_XSL SSP differential vs the stored VCJ baselines.

For each phase-2 grid point (ages {1,3,9,13.5} x [Z/H] {-1.5,-1,-0.5,0,0.25}),
build a MILES_XSL SSP (same isochrone, same Kroupa IMF, spi_agb=True) and ratio
it against the stored pyfsps SPI SSP (baselines/spi_alf/*.npz -> pyfsps_spi_agb),
NOT against alf.  Both sides are pyfsps and share construction, so the ratio is
the pure spectral-LIBRARY difference.  No gates, no tuning: differences are the
science.  Per-star attribution of these differentials is in
miles_xsl_attribution.py.

spi_agb=True for MILES_XSL: the audit (miles_xsl_audit.py) shows the
cool-giant/AGB corner is empirically covered, and matching the baseline's
spi_agb=True isolates the library difference from AGB routing.

Bands: blue 3600-4200, optical 4200-8800, NIR-a 8800-10000, NIR-b 10000-11000
(NIR-b quarantined pending Meng's sampling answer).  Reports median & p95 of
|ratio-1| and the 4x5 overview.

Run:
    cd ~/Software/pyfsps
    SPS_HOME=$HOME/Software/fsps .venv/bin/python \
        tests/validation/miles_xsl_ssp_diff.py
"""
import os
import sys
import csv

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
ZHS = [-1.5, -1.0, -0.5, 0.0, 0.25]
BANDS = [("blue", 3600, 4200), ("optical", 4200, 8800),
         ("NIR_a", 8800, 10000), ("NIR_b", 10000, 11000)]
NORM_LO, NORM_HI = 4900.0, 5100.0


def tag(a, z):
    return f"t{a:04.1f}_Z{'p' if z >= 0 else 'm'}{abs(z):.2f}"


def norm(wave, spec):
    m = (wave >= NORM_LO) & (wave <= NORM_HI)
    return spec / np.median(spec[m])


def bandstat(wave, ratio, lo, hi):
    m = (wave >= lo) & (wave <= hi) & np.isfinite(ratio)
    d = np.abs(ratio[m] - 1.0)
    return float(np.median(d)), float(np.percentile(d, 95))


def main():
    os.makedirs(OUT, exist_ok=True)
    mxl = MilesXslLibrary()
    mxl.assert_no_extra_smoothing(100.0)
    libs = SpecLibraries(mxl)

    results, rows = {}, []
    print(f"{'point':>16}  " + " ".join(f"{bn:>13}" for bn, _, _ in BANDS) + "  [med/p95 %]")
    for a in AGES:
        for z in ZHS:
            b = np.load(os.path.join(BASE, f"spi_alf_{tag(a, z)}.npz"))
            wave, spi = b["wave"], b["pyfsps_spi_agb"]
            w, s, _, _ = build_ssp(zh=z, log_age=float(np.log10(a*1e9)), lib=mxl,
                                   imf_name="kroupa", libs=libs, spi_agb=True)
            mxl_n = norm(wave, np.interp(wave, w, s / w**2))
            ratio = mxl_n / spi
            st = {bn: bandstat(wave, ratio, lo, hi) for bn, lo, hi in BANDS}
            results[(a, z)] = dict(wave=wave, ratio=ratio)
            row = dict(age=a, zh=z)
            for bn, _, _ in BANDS:
                row[f"{bn}_med"], row[f"{bn}_p95"] = st[bn]
            rows.append(row)
            cells = " ".join(f"{st[bn][0]*100:5.2f}/{st[bn][1]*100:5.2f}" for bn, _, _ in BANDS)
            print(f"{tag(a, z):>16}  {cells}")

    with open(os.path.join(OUT, "ssp_diff.csv"), "w", newline="") as f:
        fn = ["age", "zh"] + [f"{bn}_{s}" for bn, _, _ in BANDS for s in ("med", "p95")]
        wtr = csv.DictWriter(f, fieldnames=fn); wtr.writeheader()
        for r in rows:
            wtr.writerow(r)

    # 4x5 overview
    fig, axes = plt.subplots(len(AGES), len(ZHS), figsize=(17, 10.5),
                             sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.08, wspace=0.06)
    for i, a in enumerate(AGES):
        for j, z in enumerate(ZHS):
            ax = axes[i, j]
            R = results[(a, z)]
            ax.axhline(1.0, color="k", lw=0.7, ls="--")
            for edge in (4200, 8800, 10000):
                ax.axvline(edge, color="0.85", lw=0.5)
            ax.plot(R["wave"], R["ratio"], color="purple", lw=0.5)
            if i == 0:
                ax.set_title(f"[Z/H]={z:+.2f}", fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{a:g} Gyr\nMXL / SPI", fontsize=9)
            if i == len(AGES)-1:
                ax.set_xlabel(r"Wavelength (Å)", fontsize=9)
            ax.tick_params(labelsize=8)
    axes[0, 0].set_xlim(3600, 11000); axes[0, 0].set_ylim(0.80, 1.20)
    fig.suptitle("MILES_XSL / SPI SSP differential (same isochrone+IMF, spi_agb=True)\n"
                 "rows: age   cols: [Z/H]   NOT gated: differences are library science "
                 "(NIR-b >10000 Å quarantined)", fontsize=12)
    fig.savefig(os.path.join(OUT, "miles_xsl_ssp_differential.png"), dpi=130, bbox_inches="tight")
    print(f"\nsaved overview + ssp_diff.csv in {OUT}")


if __name__ == "__main__":
    main()
