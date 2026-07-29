"""
Per-star comparison: MILES_XSL vs SPI on the 9 Gyr solar isochrone.

Both libraries evaluated at identical (Teff, logg, Z), smoothed to a common
sigma = 100 km/s, ratioed over 3600-25000 A (SPI's blue floor is 3600 A; the
full red extent to 2.5 um is shown).  Adds a warm/hot dwarf panel
(6500/7500/8500 K) for the young-MSTO regime that motivates the library swap.
Per-star median |MXL/SPI-1| is reported in the phase-2 bands with the NIR split
at 10000 A (the 50->300 km/s sampling change; NIR-b pending Meng's answer).

Needs the alfalpha stack only indirectly (SPILibrary + smooth_spi); no alf
grids.  Requires $SPS_HOME and PYFSPS_MILES_XSL_DIR (or the default path).

Run:
    cd ~/Software/pyfsps
    SPS_HOME=$HOME/Software/fsps .venv/bin/python \
        tests/validation/miles_xsl_compare_star.py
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
sys.path.insert(0, HERE)   # for smooth_spi in spi_alf_validate

from pyfsps.speclib import MilesXslLibrary, SPILibrary, Z_SOLAR_C3K
from pyfsps.isochrones import get_isochrone
from pyfsps.getspec import GSIG4PI
from spi_alf_validate import smooth_spi     # SPI native -> 100 km/s (MILES/IRTF FWHM)

OUT = os.path.join(HERE, "out", "miles_xsl")
ZH, LOG_AGE = 0.0, 9.95            # 9 Gyr ~ nearest MIST node for star selection
NORM = 5500.0
WLO, WHI = 3600, 25000
BANDS = [("blue", 3600, 4200), ("optical", 4200, 8800),
         ("NIR_a", 8800, 10000), ("NIR_b", 10000, 25000)]   # split at 10000 = sampling change


def main():
    os.makedirs(OUT, exist_ok=True)
    spi = SPILibrary()             # dispatch="vcj17" by default
    mxl = MilesXslLibrary()
    mxl.assert_no_extra_smoothing(100.0)      # MILES_XSL native == target: no smoothing
    cw = mxl.wave[(mxl.wave >= WLO) & (mxl.wave <= WHI)]

    def spi_on_grid(teff, logg):
        raw = spi._spi_spectrum_fnu(teff, logg, ZH)
        if raw is None:
            return None
        wl, sm = smooth_spi(spi.wave, raw)
        return np.interp(cw, wl, sm / np.interp(NORM, wl, sm))

    def mxl_on_grid(teff, logg):
        fnu = mxl.get_spectrum(teff, logg, Z_SOLAR_C3K)
        fl = fnu / mxl.wave**2
        return np.interp(cw, mxl.wave, fl / np.interp(NORM, mxl.wave, fl))

    def bandstats(ratio):
        out = {}
        for name, lo, hi in BANDS:
            m = (cw >= lo) & (cw <= hi) & np.isfinite(ratio)
            out[name] = float(np.median(np.abs(ratio[m] - 1))) if m.any() else np.nan
        return out

    iso = get_isochrone(ZH, LOG_AGE)
    teff_arr, lbol_arr = 10**iso["logt"], 10**iso["logl"]
    loggi = np.log10(GSIG4PI * iso["mact"] / lbol_arr) + 4.0 * iso["logt"]
    ok = (iso["phase"] < 5) & (teff_arr >= 3000) & (teff_arr <= 12000)
    bins = [(3000, 3600, "RGB/cool giant"), (3900, 4300, "K giant"),
            (4500, 5200, "G giant"), (5300, 5900, "subgiant"), (5900, 6300, "MSTO ~6100 K")]
    stars = []
    for lo, hi, lab in bins:
        m = ok & (teff_arr >= lo) & (teff_arr < hi)
        if not m.any():
            continue
        j = np.where(m)[0][np.argmax(iso["logl"][m])]
        stars.append(dict(label=lab, teff=float(teff_arr[j]), logg=float(loggi[j]),
                          logl=float(iso["logl"][j])))
    for t in (6500, 7500, 8500):
        stars.append(dict(label=f"{t} K dwarf", teff=float(t), logg=4.3, logl=np.nan))

    n = len(stars)
    fig, axes = plt.subplots(n, 2, figsize=(15, 2.4 * n),
                             gridspec_kw={"width_ratios": [3, 1]})
    fig.subplots_adjust(hspace=0.45, wspace=0.14)
    print(f"{'star':>16} {'Teff':>6} {'logg':>5}  "
          f"{'blue':>7} {'optical':>7} {'NIRa':>7} {'NIRb':>7}   "
          f"[median |MXL/SPI-1| %; NIRa 8.8-10k, NIRb 10-25k]")
    for i, st in enumerate(stars):
        ss, mm = spi_on_grid(st["teff"], st["logg"]), mxl_on_grid(st["teff"], st["logg"])
        axsp, axrt = axes[i, 0], axes[i, 1]
        if ss is None:
            axsp.text(0.5, 0.5, "outside SPI range", transform=axsp.transAxes, ha="center")
            continue
        ratio = mm / ss
        bs = bandstats(ratio)
        print(f"{st['label']:>16} {st['teff']:6.0f} {st['logg']:5.2f}  "
              f"{bs['blue']*100:7.3f} {bs['optical']*100:7.3f} "
              f"{bs['NIR_a']*100:7.3f} {bs['NIR_b']*100:7.3f}")
        axsp.plot(cw, ss, color="tomato", lw=0.8, label="SPI (vcj17)", zorder=3)
        axsp.plot(cw, mm, color="steelblue", lw=0.9, alpha=0.85, label="MILES_XSL", zorder=2)
        axsp.set_ylabel(r"$F_\lambda/F_\lambda(5500)$", fontsize=8)
        ll = f", logL={st['logl']:.2f}" if np.isfinite(st['logl']) else ""
        axsp.set_title(f"{st['label']}   Teff={st['teff']:.0f} K, logg={st['logg']:.2f}{ll}",
                       fontsize=9, loc="left")
        axsp.set_ylim(bottom=0); axsp.set_xlim(WLO, WHI)
        axsp.axvline(10000, color="0.8", lw=0.6, ls=":")
        if i == 0:
            axsp.legend(fontsize=8)
        axrt.axhline(1, color="k", lw=0.8, ls="--")
        axrt.axvline(10000, color="0.7", lw=0.6, ls=":")
        axrt.plot(cw, ratio, color="purple", lw=0.7)
        axrt.set_ylabel("MXL / SPI", fontsize=8); axrt.set_ylim(0.8, 1.2)
        axrt.set_xlim(WLO, WHI); axrt.yaxis.set_label_position("right"); axrt.yaxis.tick_right()
        if i == n - 1:
            axsp.set_xlabel("Wavelength (Å)"); axrt.set_xlabel("Wavelength (Å)")

    fig.suptitle("MILES_XSL vs SPI (vcj17) per star — 9 Gyr solar isochrone + warm/hot dwarfs, "
                 "both at σ=100 km/s", fontsize=11, y=1.005)
    p = os.path.join(OUT, "miles_xsl_compare_star.png")
    fig.savefig(p, dpi=135, bbox_inches="tight")
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
