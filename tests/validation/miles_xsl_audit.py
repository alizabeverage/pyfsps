"""MILES_XSL flux-fraction audit, SPI (vcj17) vs MILES_XSL.

For each library at ages {0.5,0.8,1,3,9} Gyr solar, the fraction of band flux
(blue/optical/NIR-a) carried by:
  (a) cool giants  Teff < 4000 K
  (b) MSTO         6000-9500 K
  (c/d) theoretical spectra: MILES_XSL -> stars in C3K-fill grid cells
                             SPI       -> stars where the polynomial falls back
                                          to C3K (out of empirical envelope)
Both libraries routed with spi_agb=True so cool/AGB stars use the MAIN library
(this is the "what does the library itself carry" audit).
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from pyfsps.speclib import MilesXslLibrary, SPILibrary, C3KLibrary, Z_SOLAR_C3K
from pyfsps.ssp import interp_speclib_to_zh
from pyfsps.isochrones import MISTIsochrones
from pyfsps.getspec import (SpecLibraries, get_star_spectrum, GSIG4PI,
                            LOGT_PAGB_MIN, LOGT_AGB_MAX)
from pyfsps.postprocess import smooth_velocity, library_sigma_kms

OUT = os.path.join(HERE, "out", "miles_xsl")
AGES = [0.5, 0.8, 1.0, 3.0, 9.0]
ZH = 0.0
CLIGHT = 2.99792458e18   # A/s
BANDS = [("blue", 3600, 4200), ("optical", 4200, 8800), ("NIR_a", 8800, 10000)]
CATS = ["cool_giant", "MSTO", "theoretical"]
EMP_THRESH = 0.001   # true C3K-fill = ~machine agreement (~0.04%); 0.5-1% = empirical


def band_lum(wave, lnu, lo, hi):
    m = (wave >= lo) & (wave <= hi)
    llam = lnu[m] * CLIGHT / wave[m]**2
    return np.trapezoid(llam, wave[m])


def milesxsl_fill_mask(mxl, c3k):
    """Boolean (NLOGG, NLOGT): True where MILES_XSL == C3K (theoretical fill)."""
    teff = 10**mxl.logt_grid
    g0 = mxl._load_metallicity(int(np.argmin(np.abs(mxl.zh_grid))))
    lam_c3k, sig_c3k = library_sigma_kms("c3k")
    band = (mxl.wave >= 4000) & (mxl.wave <= 9000)
    wb = mxl.wave[band]
    sig_med = np.nanmedian(np.interp(c3k.wave, lam_c3k, np.nan_to_num(sig_c3k))
                           [(c3k.wave > 4000) & (c3k.wave < 9000)])
    sig_sub = float(np.sqrt(max(100.0**2 - sig_med**2, 0.0)))
    fill = np.zeros((mxl.NLOGG, mxl.NLOGT), bool)
    for ig in range(mxl.NLOGG):
        for it in range(mxl.NLOGT):
            mb = g0[ig, it, band]
            if (mb == 0).all():
                fill[ig, it] = True    # UV-only cell: not empirical here
                continue
            cs = smooth_velocity(c3k.wave, c3k.get_spectrum(teff[it], mxl.logg_grid[ig],
                                 Z_SOLAR_C3K), sig_sub, 3500, 9500)
            cb = np.interp(wb, c3k.wave, cs)
            good = (mb > 0) & (cb > 0)
            if good.sum() < 10:
                fill[ig, it] = True
                continue
            r = mb[good] / cb[good]; r = r/np.median(r)
            fill[ig, it] = np.median(np.abs(r-1)) < EMP_THRESH
    return fill


def audit_one(lib, libs, iso, is_spi, fill_mask=None):
    from pyfsps.isochrones import Z_SOLAR as MISTZ  # noqa
    speclib_z = interp_speclib_to_zh(lib, ZH)
    feh = ZH
    wmbasic_z = libs.wmbasic_at_zh(ZH)
    orich_logt_z = libs.orich_logt_at_zh(ZH)
    from pyfsps.imf import RAW_IMF_FUNCTIONS  # noqa
    from pyfsps.ssp import imf_weights
    weights = imf_weights(iso["mini"], "kroupa")

    # per-band accumulators
    tot = {b[0]: 0.0 for b in BANDS}
    cat = {c: {b[0]: 0.0 for b in BANDS} for c in CATS}
    for j in range(len(iso)):
        w = weights[j]
        if w == 0:
            continue
        star = iso[j]
        mact, logl, logt = float(star["mact"]), float(star["logl"]), float(star["logt"])
        phase, ffco = float(star["phase"]), float(star["composition"])
        teff = 10**logt
        loggi = np.log10(GSIG4PI * mact / 10**logl) + 4.0 * logt
        sp = get_star_spectrum(mact=mact, logl=logl, logt=logt, phase=phase, ffco=ffco,
                               speclib_z=speclib_z, libs=libs, orich_logt_z=orich_logt_z,
                               wmbasic_z=wmbasic_z, feh=feh, spi_agb=True)
        # classify
        flags = []
        if teff < 4000:
            flags.append("cool_giant")
        if 6000 <= teff <= 9500:
            flags.append("MSTO")
        if is_spi:
            if lib._spi_spectrum_fnu(teff, loggi, feh) is None:
                flags.append("theoretical")
        else:
            it = int(np.argmin(np.abs(lib.logt_grid - logt)))
            ig = int(np.argmin(np.abs(lib.logg_grid - loggi)))
            if fill_mask[ig, it]:
                flags.append("theoretical")
        for b, lo, hi in BANDS:
            bl = w * band_lum(lib.wave, sp, lo, hi)
            tot[b] += bl
            for f in flags:
                cat[f][b] += bl
    return {c: {b: (cat[c][b]/tot[b] if tot[b] > 0 else 0.0) for b in tot} for c in CATS}


def main():
    isoset = MISTIsochrones()
    nodes = np.array(sorted(isoset.read_isochrone_file(0.0).keys()))

    print("Loading SPI (vcj17)..."); spi = SPILibrary(); spi_libs = SpecLibraries(spi)
    print("Loading MILES_XSL..."); mxl = MilesXslLibrary(); mxl_libs = SpecLibraries(mxl)
    print("Building C3K-fill mask..."); c3k = C3KLibrary(); fill = milesxsl_fill_mask(mxl, c3k)

    results = {"SPI": {}, "MILES_XSL": {}}
    for age in AGES:
        la = nodes[np.argmin(np.abs(nodes - np.log10(age*1e9)))]
        iso = isoset.read_isochrone_file(0.0)[la]
        print(f"age {age} Gyr (node {la:.4f}, {len(iso)} stars)")
        results["SPI"][age] = audit_one(spi, spi_libs, iso, True)
        results["MILES_XSL"][age] = audit_one(mxl, mxl_libs, iso, False, fill)

    # print table
    for lib in ("SPI", "MILES_XSL"):
        print(f"\n=== {lib}: band flux fraction by category ===")
        print(f"{'age':>5} " + " ".join(f"{c[:8]:>10}({b[0][:3]})" for c in CATS for b in BANDS))
        for age in AGES:
            r = results[lib][age]
            cells = " ".join(f"{r[c][b[0]]*100:14.1f}" for c in CATS for b in BANDS)
            print(f"{age:>5} {cells}")

    # figure: rows=bands, cols=libraries, lines=categories
    colors = {"cool_giant": "tomato", "MSTO": "steelblue", "theoretical": "gray"}
    fig, axes = plt.subplots(len(BANDS), 2, figsize=(12, 9), sharex=True, sharey=True)
    for r, (bname, _, _) in enumerate(BANDS):
        for c, lib in enumerate(("SPI", "MILES_XSL")):
            ax = axes[r, c]
            for cat in CATS:
                y = [results[lib][age][cat][bname]*100 for age in AGES]
                ax.plot(AGES, y, "o-", color=colors[cat], lw=1.4, ms=4,
                        label=cat if (r == 0 and c == 0) else None)
            ax.set_xscale("log"); ax.set_ylim(0, 100)
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title(lib, fontsize=11)
            if c == 0:
                ax.set_ylabel(f"{bname}\n% of band flux", fontsize=9)
            if r == len(BANDS)-1:
                ax.set_xlabel("age (Gyr)")
            ax.set_xticks(AGES); ax.set_xticklabels([str(a) for a in AGES])
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("What did XSL buy us — band flux fraction by stellar category "
                 "(solar, Kroupa, spi_agb=True)", fontsize=12)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "miles_xsl_audit.png")
    fig.savefig(out, dpi=135, bbox_inches="tight")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
