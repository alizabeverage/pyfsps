"""
MILES_XSL characterization: coverage/zero-pixel map + C3K seam map.

Read-only characterization of Meng Gu's MILES+XSL hybrid empirical library
(``MilesXslLibrary``).  Produces two figures in tests/validation/out/miles_xsl/:

  milesxsl_coverage.png  fraction of nonzero pixels per (Teff, logg) at solar,
                         plus a per-segment zero-pixel census across all 13
                         [Fe/H] files.  Reveals the UV-only hot/low-gravity
                         corner (populated 1500-3600 A, zeroed redward).

  milesxsl_seam.png      MILES_XSL / C3K(smoothed to 100 km/s) median |ratio-1|
                         over 4000-9000 A, per (Teff, logg) at solar.  Dark
                         (~machine agreement) = theoretical C3K fill; bright
                         (percent-level) = empirical stars.  Delineates the
                         empirical envelope.

Run:
    cd ~/Software/pyfsps
    SPS_HOME=$HOME/Software/fsps .venv/bin/python \
        tests/validation/miles_xsl_characterize.py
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

from pyfsps.speclib import MilesXslLibrary, C3KLibrary, Z_SOLAR_C3K
from pyfsps.postprocess import smooth_velocity, library_sigma_kms

OUT = os.path.join(HERE, "out", "miles_xsl")
SEGS = [("UV 1500-3000", 1500, 3000),
        ("opt/NIR 3000-10000", 3000, 10000),
        ("NIR 10000-25000", 10000, 25000)]
EMP_THRESH = 0.005     # median |ratio-1| above this = empirical (not C3K fill)


def coverage_map(lib, teff, logg, wave):
    print("=== zero-pixel census per [Fe/H] file ===")
    print(f"{'[Fe/H]':>7} {'zero-spectra':>13} {'partial(1+ zero pix)':>21} "
          f"{'UV%':>6} {'opt%':>6} {'NIR%':>6}")
    seg_masks = [(wave >= lo) & (wave < hi) for _, lo, hi in SEGS]
    for iz in range(lib.zh_grid.size):
        grid = lib._load_metallicity(iz)
        per = (grid == 0).sum(axis=2)
        allz = (grid == 0).all(axis=2)
        partial = (per > 0) & (~allz)
        segpct = [100.0 * (grid[:, :, sm] == 0).mean() for sm in seg_masks]
        print(f"{lib.zh_grid[iz]:+7.2f} {allz.sum():>13d} {partial.sum():>21d} "
              f"{segpct[0]:6.2f} {segpct[1]:6.2f} {segpct[2]:6.2f}")

    grid0 = lib._load_metallicity(int(np.argmin(np.abs(lib.zh_grid))))
    frac = (grid0 != 0).mean(axis=2)
    ext = [teff[0], teff[-1], logg[0], logg[-1]]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    im = ax.imshow(frac, origin="lower", aspect="auto", extent=ext,
                   vmin=0, vmax=1, cmap="viridis")
    ax.set_xscale("log")
    ax.set_title("MILES_XSL solar: fraction of nonzero pixels per (Teff, logg)\n"
                 "dark corner = UV-only (populated 1500-3600 Å, zeroed redward)")
    ax.set_xlabel("Teff (K)"); ax.set_ylabel("logg")
    plt.colorbar(im, ax=ax, label="nonzero fraction")
    p = os.path.join(OUT, "milesxsl_coverage.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"saved {p}")
    return grid0, ext


def seam_map(lib, c3k, grid0, teff, logg, wave, ext):
    print("\n=== C3K seam map at solar ===")
    lam_c3k, sig_c3k = library_sigma_kms("c3k")
    band = (wave >= 4000) & (wave <= 9000)
    wb = wave[band]
    sig_med = np.nanmedian(np.interp(c3k.wave, lam_c3k, np.nan_to_num(sig_c3k))
                           [(c3k.wave > 4000) & (c3k.wave < 9000)])
    sig_sub = float(np.sqrt(max(100.0**2 - sig_med**2, 0.0)))

    seam = np.full((lib.NLOGG, lib.NLOGT), np.nan)
    for ig in range(lib.NLOGG):
        for it in range(lib.NLOGT):
            mb = grid0[ig, it, band]
            if (mb == 0).all():
                continue
            cs = smooth_velocity(c3k.wave,
                                 c3k.get_spectrum(teff[it], logg[ig], Z_SOLAR_C3K),
                                 sig_sub, min_wave=3500, max_wave=9500)
            cb = np.interp(wb, c3k.wave, cs)
            good = (mb > 0) & (cb > 0)
            if good.sum() < 10:
                continue
            r = mb[good] / cb[good]
            r = r / np.median(r)
            seam[ig, it] = np.median(np.abs(r - 1.0))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    im = ax.imshow(np.log10(seam * 100 + 1e-3), origin="lower", aspect="auto",
                   extent=ext, cmap="magma")
    ax.set_xscale("log")
    ax.set_xlabel("Teff (K)"); ax.set_ylabel("logg")
    ax.set_title("MILES_XSL / C3K(σ=100) median |ratio-1| over 4000-9000 Å (log10 %)\n"
                 "dark = machine agreement (theoretical fill); bright = empirical")
    plt.colorbar(im, ax=ax, label="log10(median |ratio-1| %)")
    p = os.path.join(OUT, "milesxsl_seam.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"saved {p}")

    # empirical envelope report
    print("\n=== empirical envelope (solar) ===")
    print(f"{'logg':>6} {'empirical up to':>16} {'min seam %':>11}")
    for ig in range(lib.NLOGG):
        row = seam[ig]
        emp = (row > EMP_THRESH) & np.isfinite(row)
        hi = teff[emp].max() if emp.any() else np.nan
        print(f"{logg[ig]:+6.1f} {hi:16.0f} {np.nanmin(row)*100:11.3f}")
    return seam


def main():
    os.makedirs(OUT, exist_ok=True)
    lib = MilesXslLibrary()
    teff = 10 ** lib.logt_grid
    grid0, ext = coverage_map(lib, teff, lib.logg_grid, lib.wave)
    c3k = C3KLibrary()
    seam_map(lib, c3k, grid0, teff, lib.logg_grid, lib.wave, ext)
    print(f"\nFigures in {OUT}")


if __name__ == "__main__":
    main()
