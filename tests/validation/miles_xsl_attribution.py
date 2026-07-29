"""
Differential-weighted attribution of the MILES_XSL / SPI SSP differential.

For a grid point, the anchor-normalized band differential decomposes exactly:

  Let a_i = w_i * band-integrated L_lambda of star i (MILES_XSL),
      b_i = w_i * band-integrated L_lambda of star i (SPI),
      F_i = b_i / sum(b)          (SPI band flux fraction),
      r_i = a_i / b_i             (per-star band ratio).
  Unnormalized band ratio  U   = sum(a)/sum(b) = sum_i F_i r_i,
  so  U - 1 = sum_i F_i (r_i - 1)  -- an EXACT decomposition (closes to
  floating point).  The same holds for the 4900-5100 A anchor "band" (U_a).
  The reported normalized differential is  D = U / U_a - 1.

We rank stars by |band contribution| c_i = F_i (r_i - 1) but display the SIGNED
value, and report the anchor contributions separately so the 5000 A anchor
effect never smears across the band ranking.  Deliverables per band: a ranked
signed table (top 15) and an HR (logT, logg) map colored by signed contribution.

Run:
    cd ~/Software/pyfsps
    SPS_HOME=$HOME/Software/fsps .venv/bin/python \
        tests/validation/miles_xsl_attribution.py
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
sys.path.insert(0, HERE)

from pyfsps.speclib import MilesXslLibrary, SPILibrary
from pyfsps.ssp import SpecLibraries, imf_weights, interp_speclib_to_zh
from pyfsps.isochrones import MISTIsochrones, get_isochrone
from pyfsps.getspec import get_star_spectrum, GSIG4PI

OUT = os.path.join(HERE, "out", "miles_xsl")
CLIGHT = 2.99792458e18
POINTS = [(1.0, -0.5, "worst"), (9.0, 0.0, "control")]
BANDS = [("blue", 3600, 4200), ("optical", 4200, 8800),
         ("NIR_a", 8800, 10000), ("NIR_b", 10000, 11000)]   # NIR_b flagged
ANCHOR = (4900, 5100)


def band_int(wave, lnu, lo, hi):
    m = (wave >= lo) & (wave <= hi)
    return np.trapezoid(lnu[m] * CLIGHT / wave[m]**2, wave[m])


def per_star_bandflux(lib, libs, iso, wgt, z, lo, hi):
    """IMF-weighted band-integrated L_lambda per star for `lib`."""
    speclib_z = interp_speclib_to_zh(lib, z)
    wmb = libs.wmbasic_at_zh(z)
    orl = libs.orich_logt_at_zh(z)
    out = np.zeros(len(iso))
    for j in np.where(wgt > 0)[0]:
        sp = get_star_spectrum(mact=float(iso["mact"][j]), logl=float(iso["logl"][j]),
                               logt=float(iso["logt"][j]), phase=float(iso["phase"][j]),
                               ffco=float(iso["composition"][j]), speclib_z=speclib_z,
                               libs=libs, orich_logt_z=orl, wmbasic_z=wmb, feh=z, spi_agb=True)
        out[j] = wgt[j] * band_int(lib.wave, sp, lo, hi)
    return out


def decompose(a, b):
    """Signed per-star contributions c_i = F_i (r_i - 1) to U-1 = sum(a)/sum(b)-1."""
    A, B = a.sum(), b.sum()
    F = np.where(B > 0, b / B, 0.0)
    r = np.where(b > 0, a / np.where(b > 0, b, 1.0), 0.0)
    c = F * (r - 1.0)                       # closes: sum(c) = A/B - 1
    return c, F, r, A / B


def main():
    os.makedirs(OUT, exist_ok=True)
    mxl = MilesXslLibrary(); mlibs = SpecLibraries(mxl)
    spi = SPILibrary(); slibs = SpecLibraries(spi)
    isoset = MISTIsochrones()

    lines = ["# MILES_XSL / SPI SSP differential — signed contribution decomposition\n"]
    for age, z, kind in POINTS:
        nodes = np.array(sorted(isoset.read_isochrone_file(z).keys()))
        node = nodes[np.argmin(np.abs(nodes - np.log10(age*1e9)))]
        iso = get_isochrone(z, node)
        wgt = imf_weights(iso["mini"], "kroupa")
        teff = 10**iso["logt"]
        loggi = np.log10(GSIG4PI * iso["mact"] / 10**iso["logl"]) + 4.0 * iso["logt"]

        # anchor contributions (compute once)
        a_anc = per_star_bandflux(mxl, mlibs, iso, wgt, z, *ANCHOR)
        b_anc = per_star_bandflux(spi, slibs, iso, wgt, z, *ANCHOR)
        c_anc, _, _, Ua = decompose(a_anc, b_anc)

        hdr = f"\n## {kind}: {age:g} Gyr, [Z/H]={z:+.2f}   (anchor U_a-1 = {(Ua-1)*100:+.3f}%)\n"
        print(hdr.strip()); lines.append(hdr)

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharex=True, sharey=True)
        for bi, (bn, lo, hi) in enumerate([b for b in BANDS if b[0] != "NIR_b"]):
            a = per_star_bandflux(mxl, mlibs, iso, wgt, z, lo, hi)
            b = per_star_bandflux(spi, slibs, iso, wgt, z, lo, hi)
            c, F, r, U = decompose(a, b)
            D = U / Ua - 1.0                       # normalized band differential
            closure = (c.sum()) - (U - 1.0)        # must be ~0

            # rank by |band contribution|, display signed
            order = np.argsort(np.abs(c))[::-1][:15]
            tab = [f"\n### {bn}: U-1={((U-1)*100):+.3f}%  anchor={((Ua-1)*100):+.3f}%  "
                   f"normalized D={D*100:+.3f}%  (closure {closure*100:+.2e}%)\n",
                   f"{'Teff':>6} {'logg':>5} {'phase':>5} {'F_band%':>8} "
                   f"{'r_i-1%':>8} {'contrib%':>9} {'anchor_c%':>10}\n"]
            for j in order:
                tab.append(f"{teff[j]:6.0f} {loggi[j]:5.2f} {int(iso['phase'][j]):5d} "
                           f"{F[j]*100:8.2f} {(r[j]-1)*100:8.2f} {c[j]*100:+9.3f} "
                           f"{c_anc[j]*100:+10.3f}\n")
            block = "".join(tab)
            print(block); lines.append(block)

            # HR map colored by signed contribution
            ax = axes[bi]
            sig = c * 100
            vmax = np.percentile(np.abs(sig[wgt > 0]), 99) or 1e-3
            sc = ax.scatter(iso["logt"][wgt > 0], loggi[wgt > 0], c=sig[wgt > 0],
                            cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=14, edgecolors="none")
            ax.set_xlim(iso["logt"][wgt > 0].max()+0.02, iso["logt"][wgt > 0].min()-0.02)
            ax.set_ylim(loggi[wgt > 0].max()+0.3, loggi[wgt > 0].min()-0.3)
            ax.set_title(f"{bn}  (D={D*100:+.2f}%)", fontsize=10)
            ax.set_xlabel("log Teff")
            if bi == 0:
                ax.set_ylabel("logg")
            plt.colorbar(sc, ax=ax, label="signed contrib %")
        fig.suptitle(f"Signed band contributions to MILES_XSL/SPI differential — "
                     f"{kind}: {age:g} Gyr, [Z/H]={z:+.2f}", fontsize=12)
        p = os.path.join(OUT, f"miles_xsl_attribution_{kind}.png")
        fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
        print(f"saved {p}"); lines.append(f"\nfigure: {os.path.basename(p)}\n")

    with open(os.path.join(OUT, "attribution.md"), "w") as f:
        f.writelines(lines)
    print(f"\nwrote {os.path.join(OUT, 'attribution.md')}")


if __name__ == "__main__":
    main()
