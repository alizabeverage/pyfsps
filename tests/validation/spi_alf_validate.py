"""
SPI/VCJ validation: pyfsps SPILibrary SSPs vs alf's solar-scaled VCJ SSPs.

Ports and generalizes the old one-point visual check (9 Gyr / [Z/H]=0 / Kroupa,
no numeric metric) into a parameterized, measured, gated regression.

Gating model
------------
PRIMARY   drift gate — every ratio/spectrum array must reproduce the committed
          npz baseline in tests/validation/baselines/spi_alf/ to DRIFT_TOL.
          This is what protects the SPI path when the empirical library is
          swapped: it catches changes far too small to move a band statistic.
BACKSTOP  band gates — median and p95 of |ratio-1| in blue/optical/NIR plus the
          Mgb and NaD index regions, per GATES below.

Baselines are NEVER written automatically, and never on failure.  Regeneration
is a deliberate act: run with --write-baseline and commit the result.  See
VALIDATION_SPI.md for the regeneration procedure.

Ground truth
------------
alf ships 35 SSP files  $ALFA_INFILES/VCJ_v8_mcut0.08_t{age}_Z{z}.ssp.imf_varydoublex.s100
(VCJ v8, dated Nov 2016).  alf/src/setup.f90:51-52 maps the filename tag to the
physical grid value:
    charz  = m1.5  m1.0  m0.5  p0.0  p0.2
    charz2 = -1.50 -1.00 -0.50 +0.00 +0.25
so the "p0.2" FILE is alf's [Z/H] = +0.25 GRID POINT (the name is truncated).
Ages: 1, 3, 5, 7, 9, 11, 13.5 Gyr.  Kroupa = column kroupa_index+1 = 74
(imf1=1.3, imf2=2.3).  Rows 99:5830 -> 3590.12-11079.6 A, 5731 pts.

Both sides are asked for the SAME (age, [Z/H]) on exact alf grid points, so
there is no alf-side interpolation anywhere in this comparison.

Run
---
    cd ~/Software/pyfsps
    export SPS_HOME=$HOME/Software/fsps
    export ALFA_INFILES=$HOME/Software/alfalpha/infiles/

    # check against committed baselines (exit 1 on any gate failure)
    .venv/bin/python tests/validation/spi_alf_validate.py

    # deliberate regeneration (see VALIDATION_SPI.md before doing this)
    .venv/bin/python tests/validation/spi_alf_validate.py --write-baseline

    # ungated diagnostics (5/7 Gyr age points, +Z convention probe)
    .venv/bin/python tests/validation/spi_alf_validate.py --diagnostic
"""
import os
import sys
import csv
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")          # never pop a window; this runs headless in CI
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))      # pyfsps repo root
sys.path.insert(0, ROOT)

# Committed, frozen baselines (in git).  Regenerable products go to out/.
BASELINES = os.path.join(HERE, "baselines", "spi_alf")
OUT = os.path.join(HERE, "out", "spi_alf")

ALFALPHA = os.environ.get("PYFSPS_ALFALPHA",
                          os.path.expanduser("~/Software/alfalpha"))
if ALFALPHA not in sys.path:
    sys.path.insert(0, ALFALPHA)

from pyfsps.speclib import SPILibrary                       # noqa: E402
from pyfsps.ssp import build_ssp, SpecLibraries             # noqa: E402

# ---------------------------------------------------------------------------
# Gated grid: exact alf grid points only
# ---------------------------------------------------------------------------
AGES_GYR = [1.0, 3.0, 9.0, 13.5]
ZH_VALS = [-1.5, -1.0, -0.5, 0.0, 0.25]      # alf's own convention (setup.f90)
GRID = [(a, z) for a in AGES_GYR for z in ZH_VALS]      # 20 points

VARIANTS = ["spi_agb", "lancon_agb", "no_agb"]
FIDUCIAL = "spi_agb"          # the only variant that is gated

IMF_NAME = "kroupa"
SIGMA_KMS = 100.0             # alf model_res; alfalpha smoothspec -> sigma=0, a no-op

# ---------------------------------------------------------------------------
# Ungated diagnostics (recorded in VALIDATION_SPI.md, never gated)
# ---------------------------------------------------------------------------
DIAG_AGES = [5.0, 7.0]        # alf grid ages deliberately left out of the gate
DIAG_ZH = 0.0
ZPLUS_DIAGNOSTIC = 0.20       # probe of the +0.2/+0.25 filename-vs-grid question

# ---------------------------------------------------------------------------
# Metric definition
# ---------------------------------------------------------------------------
NORM_LO, NORM_HI = 4900.0, 5100.0      # median normalization window
WAVE_LO, WAVE_HI = 3600.0, 11000.0     # shared comparison range
BANDS = {
    "blue":    (3600.0, 4200.0),
    "optical": (4200.0, 8800.0),
    "nir":     (8800.0, 11000.0),
}
INDEX_REGIONS = {
    "Mgb": (5160.0, 5190.0),
    "NaD": (5880.0, 5910.0),
}

# ---------------------------------------------------------------------------
# Gates (approved 2026-07-28).  Band values are |ratio-1| in PERCENT.
# Set from measured maxima over the 20-point grid plus ~35-40% headroom.
# ---------------------------------------------------------------------------
DRIFT_TOL = 1e-6              # PRIMARY gate: max |new - baseline| per array

GATES = {                     # BACKSTOP gates, fiducial variant only
    "blue":    {"med": 0.90, "p95": 2.00},
    "optical": {"med": 0.60, "p95": 1.30},
    "nir":     {"med": 1.50, "p95": 2.00},
    "Mgb":     {"med": 0.40, "p95": 1.00},
    "NaD":     {"med": 0.70, "p95": 1.30},
}

# Blue-band carve-out: RETIRED 2026-07-28.  The +2-3% blue tilt at (3 Gyr,
# [Z/H] >= 0) was diagnosed as the public spigen dispatch misclassifying
# log g 3.5-4.0 turnoff/subgiant stars as giants, contrary to the published
# interpolation scheme (Villaume+17 Table 1).  SPILibrary now defaults to
# dispatch="vcj17" and all 20 points meet the global gates -- see
# VALIDATION_SPI.md section 8.  The mechanism is kept (empty) so a future
# exception again requires an explicit, reviewed entry here.
BLUE_CARVEOUT = {"med": 4.00, "p95": 9.00}
CARVEOUT_POINTS = set()

# ---------------------------------------------------------------------------
# Smoothing chain — UNCHANGED from the original compare_spi_alf.py
# ---------------------------------------------------------------------------
DLNLAM = 1e-4
FWHM_MILES_AA = 2.54
FWHM_IRTF_AA = 4.0
MILES_NIR_BOUNDARY = 7500.0
_FWHM2SIG = 2 * np.sqrt(2 * np.log(2))


def smooth_spi(wave, spec):
    """F_nu -> F_lambda, log-lambda resample, quadrature-subtract the native
    library resolution, segmented Gaussian convolution to SIGMA_KMS."""
    flam = spec / wave**2
    wave_log = np.exp(np.arange(np.log(wave[wave > 0][0]), np.log(wave[-1]), DLNLAM))
    spec_log = np.interp(wave_log, wave, flam)

    sigma_target_pix = (SIGMA_KMS / 3e5) / DLNLAM
    native_sigma_aa = np.where(wave_log < MILES_NIR_BOUNDARY,
                               FWHM_MILES_AA / _FWHM2SIG,
                               FWHM_IRTF_AA / _FWHM2SIG)
    native_sigma_pix = native_sigma_aa / (wave_log * DLNLAM)
    sigma_extra_pix = np.sqrt(np.maximum(sigma_target_pix**2 - native_sigma_pix**2, 0.))

    spec_sm = np.zeros_like(spec_log)
    seg_step = 500
    seg_overlap = int(5 * sigma_extra_pix.max()) + 1
    n = len(wave_log)
    for i0 in range(0, n, seg_step):
        i1 = min(i0 + seg_step, n)
        lo = max(0, i0 - seg_overlap)
        hi = min(n, i1 + seg_overlap)
        sig = float(np.mean(sigma_extra_pix[i0:i1]))
        tmp = gaussian_filter1d(spec_log[lo:hi], sigma=sig)
        spec_sm[i0:i1] = tmp[i0 - lo: i1 - lo]
    return wave_log, spec_sm


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _norm(wave, spec):
    """Median normalization over NORM_LO-NORM_HI (replaces the old single
    5000 A point, which was sensitive to whichever pixel landed there)."""
    m = (wave >= NORM_LO) & (wave <= NORM_HI)
    return spec / np.median(spec[m])


def band_stats(wave, ratio, lo, hi):
    m = (wave >= lo) & (wave <= hi) & np.isfinite(ratio)
    d = np.abs(ratio[m] - 1.0)
    return float(np.median(d)), float(np.percentile(d, 95))


def all_stats(wave, ratio):
    out = {}
    for name, (lo, hi) in list(BANDS.items()) + list(INDEX_REGIONS.items()):
        med, p95 = band_stats(wave, ratio, lo, hi)
        out[f"{name}_med"] = med
        out[f"{name}_p95"] = p95
    return out


def gates_for(age_gyr, zh):
    """Per-point gate table, applying the documented blue carve-out."""
    g = {k: dict(v) for k, v in GATES.items()}
    if (age_gyr, zh) in CARVEOUT_POINTS:
        g["blue"] = dict(BLUE_CARVEOUT)
    return g


# ---------------------------------------------------------------------------
# Naming / provenance
# ---------------------------------------------------------------------------
def tag(age_gyr, zh):
    zs = "p" if zh >= 0 else "m"
    return f"t{age_gyr:04.1f}_Z{zs}{abs(zh):.2f}"


def alf_filename(age_gyr, zh):
    """The VCJ .s100 file alf/alfalpha reads for this grid point."""
    zmap = {-1.5: "m1.5", -1.0: "m1.0", -0.5: "m0.5", 0.0: "p0.0", 0.25: "p0.2"}
    return os.path.join(os.environ.get("ALFA_INFILES", ""),
                        f"VCJ_v8_mcut0.08_t{age_gyr:04.1f}_Z{zmap[zh]}"
                        f".ssp.imf_varydoublex.s100")


def baseline_path(age_gyr, zh):
    return os.path.join(BASELINES, f"spi_alf_{tag(age_gyr, zh)}.npz")


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------
def build_variants(zh, log_age, lib, libs):
    out = {}
    w, s, ml, lbol = build_ssp(zh=zh, log_age=log_age, lib=lib,
                               imf_name=IMF_NAME, libs=libs, spi_agb=True)
    out["spi_agb"] = (w, s)
    _, s2, _, _ = build_ssp(zh=zh, log_age=log_age, lib=lib,
                            imf_name=IMF_NAME, libs=libs)
    out["lancon_agb"] = (w, s2)
    _, s3, _, _ = build_ssp(zh=zh, log_age=log_age, lib=lib,
                            imf_name=IMF_NAME, libs=libs, exclude_phases=[5])
    out["no_agb"] = (w, s3)
    return out, ml, lbol


def compute_point(age_gyr, zh_alf, grids, lib, libs, zh_py=None):
    """Build all variants at one grid point and return {arrays + stats}.

    zh_py defaults to zh_alf; it differs only in the +Z convention diagnostic.
    """
    zh_py = zh_alf if zh_py is None else zh_py
    log_age = np.log10(age_gyr * 1e9)
    variants, mass_living, lbol = build_variants(zh_py, log_age, lib, libs)

    wave_alf = grids.ssp.wave
    spec_alf = grids.get_model({"logage": np.log10(age_gyr), "zH": zh_alf,
                                "sigma": SIGMA_KMS, "velz": 0.0},
                               outwave=wave_alf)
    ok = (wave_alf >= WAVE_LO) & (wave_alf <= WAVE_HI)
    wa = wave_alf[ok]
    sa_n = _norm(wa, spec_alf[ok])

    res = {"wave": wa, "alf": sa_n,
           "age_gyr": age_gyr, "zh_alf": zh_alf, "zh_pyfsps": zh_py,
           "log_age": log_age, "mass_living": mass_living, "lbol": lbol,
           "alf_file": os.path.basename(alf_filename(age_gyr, zh_alf))}
    stats = {}
    for v in VARIANTS:
        w_nat, s_nat = variants[v]
        w_log, s_sm = smooth_spi(w_nat, s_nat)
        s_n = _norm(wa, np.interp(wa, w_log, s_sm))
        r = s_n / sa_n
        res[f"pyfsps_{v}"] = s_n
        res[f"ratio_{v}"] = r
        stats[v] = all_stats(wa, r)
    res["_stats"] = stats
    return res


# ---------------------------------------------------------------------------
# Drift check (PRIMARY gate)
# ---------------------------------------------------------------------------
DRIFT_ARRAYS = ["wave"] + [f"pyfsps_{v}" for v in VARIANTS] + \
               [f"ratio_{v}" for v in VARIANTS]


def check_drift(res, age_gyr, zh):
    """Compare computed arrays against the committed baseline.

    Returns (max_abs_drift, per_array_dict).  Raises FileNotFoundError if the
    baseline is missing -- callers must NOT silently create one.
    """
    path = baseline_path(age_gyr, zh)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    base = np.load(path, allow_pickle=False)
    per = {}
    for key in DRIFT_ARRAYS:
        if key not in base:
            per[key] = float("inf")
            continue
        a, b = np.asarray(res[key], float), np.asarray(base[key], float)
        per[key] = float("inf") if a.shape != b.shape else float(np.max(np.abs(a - b)))
    return max(per.values()), per


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
FID_COLOR = "tomato"

# Overview figure: committed as a docs asset (out/ is gitignored, so an image
# embedded in VALIDATION_SPI.md has to live somewhere tracked).
DOCS = os.path.join(ROOT, "docs")
OVERVIEW_PNG = os.path.join(DOCS, "spi_alf_overview.png")


def make_plot(res, path):
    """Per-point figure: the FIDUCIAL variant only.

    lancon_agb / no_agb are still computed and recorded in summary.csv (so an
    AGB-routing change stays visible), they are just not drawn here.
    """
    wa = res["wave"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7),
                                   gridspec_kw={"height_ratios": [3, 1]},
                                   sharex=True)
    fig.subplots_adjust(hspace=0.05)
    ax1.plot(wa, res["alf"], color="steelblue", lw=0.9, label="alf VCJ")
    ax1.plot(wa, res[f"pyfsps_{FIDUCIAL}"], color=FID_COLOR, lw=0.8, alpha=0.85,
             label=f"pyfsps {FIDUCIAL}")
    ax2.plot(wa, res[f"ratio_{FIDUCIAL}"], color=FID_COLOR, lw=0.8)

    ax1.set_ylabel(r"$F_\lambda$ (median-normalized 4900-5100 $\AA$)")
    ax1.set_ylim(bottom=0)
    ax1.legend(fontsize=9)
    ax1.set_title(f"pyfsps SPI vs alf VCJ — {res['age_gyr']} Gyr, Kroupa, "
                  f"[Z/H]={res['zh_alf']:+.2f}, $\\sigma$={SIGMA_KMS:.0f} km/s",
                  fontsize=10)
    ax2.axhline(1, color="k", lw=0.7, ls="--")
    for lo, hi in BANDS.values():
        ax2.axvline(lo, color="0.8", lw=0.5)
        ax2.axvline(hi, color="0.8", lw=0.5)
    ax2.set_ylabel(f"pyfsps {FIDUCIAL} / alf")
    ax2.set_xlabel(r"Wavelength ($\AA$)")
    ax2.set_ylim(0.9, 1.1)
    ax2.set_xlim(WAVE_LO, WAVE_HI)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def make_overview(path=OVERVIEW_PNG):
    """4x5 overview built from the COMMITTED fiducial baselines.

    Rows are ages, columns are [Z/H]; each panel is the fiducial ratio vs
    wavelength on shared limits.  Reads the npz baselines, so it needs no
    SPS_HOME / alfalpha and can be regenerated on its own.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nrow, ncol = len(AGES_GYR), len(ZH_VALS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(17, 10.5),
                             sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.08, wspace=0.06)

    for i, age in enumerate(AGES_GYR):
        for j, zh in enumerate(ZH_VALS):
            ax = axes[i, j]
            bp = baseline_path(age, zh)
            if not os.path.exists(bp):
                ax.text(0.5, 0.5, "no baseline", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9, color="0.5")
                continue
            d = np.load(bp, allow_pickle=False)
            carve = (age, zh) in CARVEOUT_POINTS
            if carve:
                ax.set_facecolor("#fdf0ef")
            ax.axhline(1.0, color="k", lw=0.7, ls="--", zorder=1)
            for edge in (BANDS["blue"][1], BANDS["nir"][0]):
                ax.axvline(edge, color="0.85", lw=0.6, zorder=0)
            ax.plot(d["wave"], d[f"ratio_{FIDUCIAL}"], color=FID_COLOR, lw=0.6,
                    zorder=2)
            if carve:
                ax.text(0.97, 0.06, "blue carve-out", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=7.5, color="#b03a2e")
            if i == 0:
                ax.set_title(f"[Z/H] = {zh:+.2f}", fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{age:g} Gyr\n" + r"pyfsps / alf", fontsize=10)
            if i == nrow - 1:
                ax.set_xlabel(r"Wavelength ($\AA$)", fontsize=9)
            ax.tick_params(labelsize=8)

    axes[0, 0].set_xlim(WAVE_LO, WAVE_HI)
    axes[0, 0].set_ylim(0.94, 1.06)
    fig.suptitle(
        f"pyfsps SPI ({FIDUCIAL}) / alf VCJ — Kroupa, "
        r"$\sigma$ = 100 km/s, median-normalized 4900-5100 $\AA$"
        "\nrows: age    columns: [Z/H]    grey lines: blue/optical/NIR band edges",
        fontsize=12)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
def env_problem():
    """Return a string describing why this validation cannot run, or None."""
    if not os.environ.get("SPS_HOME"):
        return "SPS_HOME is not set"
    infiles = os.environ.get("ALFA_INFILES")
    if not infiles:
        return "ALFA_INFILES is not set"
    if not os.path.isdir(infiles):
        return f"ALFA_INFILES does not exist: {infiles}"
    try:
        import spigen  # noqa: F401
    except ImportError:
        return "spigen (SPI_Utils) is not importable"
    try:
        import alfa.grids  # noqa: F401
    except ImportError:
        return f"alfa (alfalpha) is not importable from {ALFALPHA}"
    return None


def load_environment():
    """Build the expensive shared objects once: SPI library + alf grids."""
    lib = SPILibrary()
    libs = SpecLibraries(lib)
    from alfa.grids import Grids
    grids = Grids(inst_res=0)
    return lib, libs, grids


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--write-baseline", action="store_true",
                    help="DELIBERATELY overwrite the committed npz baselines. "
                         "Never happens automatically. See VALIDATION_SPI.md.")
    ap.add_argument("--diagnostic", action="store_true",
                    help="also run the ungated diagnostics (5/7 Gyr, +Z probe)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--overview-only", action="store_true",
                    help="rebuild only the 4x5 overview from the committed "
                         "baselines; needs no SPS_HOME/alfalpha")
    args = ap.parse_args()

    if args.overview_only:
        print(f"Wrote {make_overview()}")
        return 0

    problem = env_problem()
    if problem:
        sys.exit(f"cannot run SPI/alf validation: {problem}")

    os.makedirs(OUT, exist_ok=True)
    if args.write_baseline:
        os.makedirs(BASELINES, exist_ok=True)

    print("Loading pyfsps SPI library ...")
    lib, libs, grids = load_environment()
    print(f"\nalf grid: wave {grids.ssp.wave[0]:.2f}-{grids.ssp.wave[-1]:.2f} A "
          f"({len(grids.ssp.wave)} pts)")
    print(f"  agegrid  {grids.ssp.agegrid}")
    print(f"  logzgrid {grids.ssp.logzgrid}")
    print(f"  Kroupa column {grids.ssp.kroupa_index}+1 = {grids.ssp.kroupa_index + 1}")

    if args.write_baseline:
        print("\n*** --write-baseline: OVERWRITING committed baselines ***")

    rows, failures = [], []
    print(f"\n{'point':>18} {'variant':>11}  {'blue':>15} {'optical':>15} "
          f"{'NIR':>15}  {'drift':>10}")
    for age, zh in GRID:
        res = compute_point(age, zh, grids, lib, libs)
        name = tag(age, zh)
        arrays = {k: v for k, v in res.items() if k != "_stats"}

        if args.write_baseline:
            np.savez_compressed(baseline_path(age, zh), **arrays)
            drift, drift_per = 0.0, {}
        else:
            try:
                drift, drift_per = check_drift(res, age, zh)
            except FileNotFoundError as e:
                failures.append(f"{name}: MISSING BASELINE {os.path.basename(str(e))} "
                                f"(run --write-baseline deliberately, see VALIDATION_SPI.md)")
                drift, drift_per = float("inf"), {}

        g = gates_for(age, zh)
        for v in VARIANTS:
            st = res["_stats"][v]
            rows.append(dict(age_gyr=age, zh_alf=zh, zh_pyfsps=zh, variant=v,
                             gated=(v == FIDUCIAL), drift=drift,
                             mass_living=res["mass_living"], lbol=res["lbol"], **st))
            mark = ""
            if v == FIDUCIAL:
                for band, lim in g.items():
                    for stat in ("med", "p95"):
                        val = st[f"{band}_{stat}"] * 100
                        if val > lim[stat]:
                            failures.append(
                                f"{name} {band}_{stat} = {val:.3f}% > gate {lim[stat]:.2f}%")
                            mark = "  <-- BAND GATE FAIL"
                if not args.write_baseline and drift > DRIFT_TOL:
                    worst = max(drift_per, key=drift_per.get) if drift_per else "?"
                    failures.append(f"{name} drift = {drift:.3e} > {DRIFT_TOL:.0e} "
                                    f"(worst array: {worst})")
                    mark += "  <-- DRIFT FAIL"
            tail = f"{drift:10.2e}{mark}" if v == FIDUCIAL else f"{'(ungated)':>10}"
            print(f"{name:>18} {v:>11}  "
                  f"{st['blue_med']*100:6.3f}/{st['blue_p95']*100:6.3f}  "
                  f"{st['optical_med']*100:6.3f}/{st['optical_p95']*100:6.3f}  "
                  f"{st['nir_med']*100:6.3f}/{st['nir_p95']*100:6.3f}  {tail}")

        if not args.no_plots:
            make_plot(res, os.path.join(OUT, f"spi_alf_{name}.png"))

    if not args.no_plots:
        print(f"\nWrote overview {make_overview()}")

    # ---- ungated diagnostics ----
    diag_rows = []
    if args.diagnostic:
        print("\n" + "=" * 78)
        print("UNGATED DIAGNOSTICS")
        print("=" * 78)
        for age in DIAG_AGES:
            res = compute_point(age, DIAG_ZH, grids, lib, libs)
            for v in VARIANTS:
                st = res["_stats"][v]
                diag_rows.append(dict(kind="extra_age", age_gyr=age, zh_alf=DIAG_ZH,
                                      zh_pyfsps=DIAG_ZH, variant=v, **st))
            st = res["_stats"][FIDUCIAL]
            print(f"  age {age:4.1f} [Z/H]=0.00 {FIDUCIAL}: "
                  f"blue {st['blue_med']*100:6.3f}/{st['blue_p95']*100:6.3f}  "
                  f"opt {st['optical_med']*100:6.3f}/{st['optical_p95']*100:6.3f}  "
                  f"nir {st['nir_med']*100:6.3f}/{st['nir_p95']*100:6.3f}")
        for age in AGES_GYR:
            res = compute_point(age, 0.25, grids, lib, libs, zh_py=ZPLUS_DIAGNOSTIC)
            for v in VARIANTS:
                st = res["_stats"][v]
                diag_rows.append(dict(kind="zplus", age_gyr=age, zh_alf=0.25,
                                      zh_pyfsps=ZPLUS_DIAGNOSTIC, variant=v, **st))
            st = res["_stats"][FIDUCIAL]
            print(f"  age {age:4.1f} alf +0.25 vs pyfsps +0.20 {FIDUCIAL}: "
                  f"blue {st['blue_med']*100:6.3f}/{st['blue_p95']*100:6.3f}  "
                  f"opt {st['optical_med']*100:6.3f}/{st['optical_p95']*100:6.3f}  "
                  f"nir {st['nir_med']*100:6.3f}/{st['nir_p95']*100:6.3f}")

    # ---- summary table ----
    fields = ["age_gyr", "zh_alf", "zh_pyfsps", "variant", "gated", "drift",
              "blue_med", "blue_p95", "optical_med", "optical_p95",
              "nir_med", "nir_p95", "Mgb_med", "Mgb_p95", "NaD_med", "NaD_p95",
              "mass_living", "lbol"]
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    if diag_rows:
        dfields = ["kind", "age_gyr", "zh_alf", "zh_pyfsps", "variant",
                   "blue_med", "blue_p95", "optical_med", "optical_p95",
                   "nir_med", "nir_p95", "Mgb_med", "Mgb_p95", "NaD_med", "NaD_p95"]
        with open(os.path.join(OUT, "diagnostics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=dfields)
            w.writeheader()
            for r in diag_rows:
                w.writerow({k: r.get(k, "") for k in dfields})

    print(f"\nWrote {os.path.join(OUT, 'summary.csv')}")
    if args.write_baseline:
        print(f"Baselines written to {BASELINES} — COMMIT THEM (see VALIDATION_SPI.md)")
        return 0

    print("\n" + "=" * 78)
    if failures:
        print(f"FAIL — {len(failures)} gate violation(s):")
        for f_ in failures:
            print(f"  {f_}")
        return 1
    print(f"PASS — {len(GRID)} grid points, drift <= {DRIFT_TOL:.0e}, all band gates met")
    return 0


if __name__ == "__main__":
    sys.exit(main())
