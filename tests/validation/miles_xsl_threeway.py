"""
Three-way comparison: MILES_XSL vs alf and SPI vs alf, at all 20 phase-2 points.

Uses the EXACT phase-2 comparison chain: the stored VCJ baselines
(baselines/spi_alf/*.npz) already contain the phase-2 alf spectrum and the
phase-2 SPI SSP, both median-normalized over 4900-5100 A on alf's wave grid
(3600-11000 A).  We add the MILES_XSL SSP built the same way (spi_agb=True,
native sigma=100, no extra smoothing) and report, per band, median |ratio-1|
for SPI-vs-alf and MXL-vs-alf side by side.

Interpretation discipline: alf is VCJ-built, so SPI agreeing with alf is partly
circular.  Read the table as "MXL differs from the VCJ family by X; the family
(SPI vs alf) agrees internally to Y", not as alf being truth.  Points where
MXL-vs-alf < SPI-vs-alf are flagged.

Bands: blue 3600-4200, optical 4200-8800, NIR-a 8800-10000 (decisive),
NIR-b 10000-11000 (reported, quarantined pending Meng's sampling answer).

Run (needs only $SPS_HOME + MILES_XSL; alf comes from the committed baselines):
    cd ~/Software/pyfsps
    SPS_HOME=$HOME/Software/fsps .venv/bin/python \
        tests/validation/miles_xsl_threeway.py
"""
import os
import sys
import csv

import numpy as np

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
CARVEOUT = {(3.0, 0.0), (3.0, 0.25)}   # isochrone-provenance blue offset (VALIDATION_SPI sec 8)


def tag(a, z):
    return f"t{a:04.1f}_Z{'p' if z >= 0 else 'm'}{abs(z):.2f}"


def med_absdev(wave, ratio, lo, hi):
    m = (wave >= lo) & (wave <= hi) & np.isfinite(ratio)
    return float(np.median(np.abs(ratio[m] - 1.0)))


def main():
    os.makedirs(OUT, exist_ok=True)
    mxl = MilesXslLibrary()
    mxl.assert_no_extra_smoothing(100.0)
    libs = SpecLibraries(mxl)

    rows = []
    for a in AGES:
        for z in ZHS:
            b = np.load(os.path.join(BASE, f"spi_alf_{tag(a, z)}.npz"))
            wave, alf, spi = b["wave"], b["alf"], b["pyfsps_spi_agb"]
            w, s, _, _ = build_ssp(zh=z, log_age=float(np.log10(a*1e9)), lib=mxl,
                                   imf_name="kroupa", libs=libs, spi_agb=True)
            flam = s / w**2
            m = (wave >= NORM_LO) & (wave <= NORM_HI)
            mxl_n = np.interp(wave, w, flam)
            mxl_n = mxl_n / np.median(mxl_n[m])
            r_spi, r_mxl = spi / alf, mxl_n / alf
            row = dict(age=a, zh=z, carveout=(a, z) in CARVEOUT)
            for bn, lo, hi in BANDS:
                row[f"spi_{bn}"] = med_absdev(wave, r_spi, lo, hi)
                row[f"mxl_{bn}"] = med_absdev(wave, r_mxl, lo, hi)
            rows.append(row)

    # console + markdown table
    lines = ["# Three-way: MILES_XSL vs alf and SPI vs alf (median |ratio-1| %)\n",
             "\nalf is VCJ-built; SPI-vs-alf is partly circular.  Read as "
             "'MXL differs from the VCJ family by (mxl); the family agrees to (spi)'.\n"
             "closer = library nearer alf in that band; * = carve-out point "
             "(3 Gyr [Z/H]>=0 blue isochrone-provenance offset, afflicts both).\n\n"]
    hdr = (f"{'point':>15} " +
           " ".join(f"{bn+'(spi/mxl)':>17}" for bn, _, _ in BANDS))
    print(hdr); lines.append("| point | " + " | ".join(f"{bn} spi/mxl" for bn, _, _ in BANDS) + " |\n")
    lines.append("|" + "---|" * (len(BANDS)+1) + "\n")
    for r in rows:
        star = "*" if r["carveout"] else " "
        cells = []
        md = []
        for bn, _, _ in BANDS:
            s_, m_ = r[f"spi_{bn}"]*100, r[f"mxl_{bn}"]*100
            cells.append(f"{s_:6.2f}/{m_:6.2f}")
            md.append(f"{s_:.2f}/{m_:.2f}")
        print(f"{tag(r['age'], r['zh']):>14}{star} " + " ".join(f"{c:>17}" for c in cells))
        lines.append(f"| {tag(r['age'], r['zh'])}{star} | " + " | ".join(md) + " |\n")

    # NIR-a decisive summary + where MXL beats SPI
    lines.append("\n## NIR-a (decisive band): SPI-vs-alf vs MXL-vs-alf\n\n")
    print("\n=== NIR-a (decisive) ===")
    beats = []
    for r in rows:
        s_, m_ = r["spi_NIR_a"]*100, r["mxl_NIR_a"]*100
        note = "MXL closer" if m_ < s_ else "SPI closer"
        if m_ < s_:
            beats.append(tag(r["age"], r["zh"]))
        line = f"  {tag(r['age'], r['zh']):>14}: SPI {s_:5.2f}%  MXL {m_:5.2f}%  -> {note}"
        print(line); lines.append(line.strip() + "\n")

    lines.append(f"\nPoints where MXL-vs-alf < SPI-vs-alf (any band):\n")
    print("\n=== MXL closer than SPI (any band) ===")
    for r in rows:
        wins = [bn for bn, _, _ in BANDS if r[f"mxl_{bn}"] < r[f"spi_{bn}"]]
        if wins:
            line = f"  {tag(r['age'], r['zh'])}: {', '.join(wins)}"
            print(line); lines.append(line.strip() + "\n")

    with open(os.path.join(OUT, "threeway.md"), "w") as f:
        f.writelines(lines)
    with open(os.path.join(OUT, "threeway.csv"), "w", newline="") as f:
        fn = ["age", "zh", "carveout"] + [f"{lib}_{bn}" for lib in ("spi", "mxl")
                                          for bn, _, _ in BANDS]
        wtr = csv.DictWriter(f, fieldnames=fn); wtr.writeheader()
        for r in rows:
            wtr.writerow(r)
    print(f"\nwrote {os.path.join(OUT, 'threeway.md')} and threeway.csv")


if __name__ == "__main__":
    main()
