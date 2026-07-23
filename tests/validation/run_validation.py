"""
Validate the pure-Python pyfsps against compiled FSPS (python-fsps).

Runs in the reimplementation's own venv (pyfsps/.venv).  For each combination
it shells out to the matching FSPS *build* venv for ground truth, builds the
reimplementation SSPs in-process, matches by absolute Z (zmet<->[Z/H]) and by
log(age), and reports banded agreement metrics + overlay/residual plots.

    python tests/validation/run_validation.py [combo ...]
      combos: mist_c3k  mist_miles  pdva_miles   (default: all three)
"""
import os, sys, json, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))     # pyfsps repo root
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

from pyfsps.ssp import build_ssp_grid
from pyfsps.speclib import C3KLibrary, MILESLibrary
from pyfsps.isochrones import MISTIsochrones, PadovaIsochrones

GEN_FSPS = os.path.join(HERE, "gen_fsps.py")

# Locations of the four compiled-FSPS build venvs (each a python-fsps built for
# one isochrone x library pair).  Point PYFSPS_FSPS_BUILDS at the directory that
# contains  mist_miles/  pdva_miles/  pdva_c3k/  (see README "Full-grid
# validation").  mist_c3k uses this interpreter unless PYFSPS_FSPS_MIST_C3K is
# set (the default python-fsps build is MIST+C3K).
BUILDS = os.environ.get("PYFSPS_FSPS_BUILDS",
                        os.path.expanduser("~/Software/fsps_builds"))
def _build_py(name):
    return os.path.join(BUILDS, name, ".venv", "bin", "python")

# log(age) sampling: young -> old, chosen on the native 0.05-dex grids.
LOG_AGES = [8.0, 8.5, 9.0, 10.0]           # ~0.1, 0.32, 1.0, 10 Gyr
TAGES = [10**la / 1e9 for la in LOG_AGES]  # Gyr

COMBOS = {
    "mist_c3k": dict(
        fsps_py=os.environ.get("PYFSPS_FSPS_MIST_C3K", sys.executable),
        lib=C3KLibrary, iso=MISTIsochrones, zmets=[4, 8, 10]),
    "mist_miles": dict(
        fsps_py=_build_py("mist_miles"),
        lib=MILESLibrary, iso=MISTIsochrones, zmets=[4, 8, 10]),
    "pdva_miles": dict(
        fsps_py=_build_py("pdva_miles"),
        lib=MILESLibrary, iso=PadovaIsochrones, zmets=[10, 15, 20]),
    "pdva_c3k": dict(
        fsps_py=_build_py("pdva_c3k"),
        lib=C3KLibrary, iso=PadovaIsochrones, zmets=[10, 15, 20]),
}

OPT = (3500.0, 7500.0)     # MILES optical range
NIR = (7500.0, 25000.0)    # near-IR (padded/zero for MILES -> flagged)


def band_metrics(wave, py, fs, lo, hi):
    """median and 95th-percentile |relative diff| where FSPS flux > 0."""
    m = (wave >= lo) & (wave <= hi) & (fs > 0)
    if m.sum() == 0:
        return np.nan, np.nan, 0
    rel = np.abs(py[m] - fs[m]) / fs[m]
    return float(np.median(rel)), float(np.percentile(rel, 95)), int(m.sum())


def run_fsps(combo, cfg):
    """Invoke gen_fsps.py inside the combo's FSPS venv; return loaded npz dict."""
    out_npz = os.path.join(OUT, f"fsps_{combo}.npz")
    job = json.dumps({"zmets": cfg["zmets"], "tages_gyr": TAGES})
    if not os.path.exists(cfg["fsps_py"]):
        raise FileNotFoundError(
            f"FSPS build venv for '{combo}' not found: {cfg['fsps_py']}\n"
            f"Set PYFSPS_FSPS_BUILDS to the directory holding the build venvs "
            f"(mist_miles/, pdva_miles/, pdva_c3k/); see README "
            f"'Full-grid validation' for how to build them.")
    env = dict(os.environ)   # inherits the caller's SPS_HOME
    r = subprocess.run([cfg["fsps_py"], GEN_FSPS, out_npz, job],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stdout); print(r.stderr)
        raise RuntimeError(f"FSPS generation failed for {combo}")
    print("  " + r.stdout.strip())
    return dict(np.load(out_npz, allow_pickle=True))


def validate(combo):
    cfg = COMBOS[combo]
    print(f"\n{'='*70}\nCOMBO {combo}\n{'='*70}")
    fs = run_fsps(combo, cfg)
    wave_fs = fs["wave"]
    zleg = fs["zlegend"]
    libs = tuple(fs["libs"].tolist())

    iso = cfg["iso"]()
    lib = cfg["lib"]()
    zsun = iso.z_solar

    # zmet (1-based) -> absolute Z -> reimplementation [Z/H]
    zmets = cfg["zmets"]
    Zabs = [float(zleg[z - 1]) for z in zmets]
    zhs = [float(np.log10(Z / zsun)) for Z in Zabs]
    print(f"  libraries: {libs}   z_solar={zsun}")
    for z, Z, zh in zip(zmets, Zabs, zhs):
        print(f"  zmet={z:2d}  Z={Z:.5f}  ->  [Z/H]={zh:+.4f}")

    # Wavelength-grid check
    wave_py_probe = lib.wave
    same_grid = (len(wave_py_probe) == len(wave_fs) and
                 np.allclose(wave_py_probe, wave_fs, rtol=0, atol=1e-3))
    print(f"  wavelength grids identical: {same_grid} "
          f"(py {len(wave_py_probe)} vs fsps {len(wave_fs)})")

    rows = []
    spectra = {}   # (zmet, la) -> (wave, py, fs)
    for zmet, zh in zip(zmets, zhs):
        # Reimplementation: all ages at this Z in one grid call
        wave_py, specs, ages_out, ml_py, lbol_py = build_ssp_grid(
            zh=zh, log_ages=LOG_AGES, lib=lib, imf_name="kroupa", isoc=iso)
        for i, la in enumerate(ages_out):
            tage = 10**la / 1e9
            key = f"z{zmet}_t{tage:.6f}"
            fs_spec = fs[key + "_spec"]
            fs_mass = float(fs[key + "_mass"][0])
            fs_lbol = float(fs[key + "_lbol"][0])
            py_spec = specs[i]
            # put both on the FSPS grid
            if not same_grid:
                py_on = np.interp(wave_fs, wave_py, py_spec, left=0, right=0)
            else:
                py_on = py_spec
            spectra[(zmet, round(la, 3))] = (wave_fs, py_on, fs_spec)

            o_med, o_p95, o_n = band_metrics(wave_fs, py_on, fs_spec, *OPT)
            n_med, n_p95, n_n = band_metrics(wave_fs, py_on, fs_spec, *NIR)
            rows.append(dict(
                combo=combo, zmet=zmet, zh=zh, la=la, tage=tage,
                opt_med=o_med, opt_p95=o_p95,
                nir_med=n_med, nir_p95=n_p95,
                lbol_py=float(lbol_py[i]), lbol_fs=fs_lbol,
                dlbol=float(lbol_py[i]) - fs_lbol,
                mass_py=float(ml_py[i]), mass_fs=fs_mass))
    _print_table(combo, libs, rows)
    _plot(combo, libs, zmets, zhs, spectra)
    return rows


def _print_table(combo, libs, rows):
    print(f"\n  --- {combo} {libs}: |rel diff| by (age, Z) ---")
    print(f"  {'logAge':>6} {'[Z/H]':>6} | {'opt med':>8} {'opt p95':>8} "
          f"| {'nir med':>8} {'nir p95':>8} | {'dlogLbol':>9} "
          f"{'M_py':>6} {'M_fs':>6}")
    for r in rows:
        print(f"  {r['la']:6.2f} {r['zh']:+6.2f} | "
              f"{r['opt_med']:8.2%} {r['opt_p95']:8.2%} | "
              f"{r['nir_med']:8.2%} {r['nir_p95']:8.2%} | "
              f"{r['dlbol']:+9.3f} {r['mass_py']:6.3f} {r['mass_fs']:6.3f}")


def _plot(combo, libs, zmets, zhs, spectra):
    zmet0, zh0 = zmets[-1], zhs[-1]   # solar-most bin for overlays
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1]))
    ax, axr = axes
    for la in [round(a, 3) for a in LOG_AGES]:
        if (zmet0, la) not in spectra:
            continue
        w, py, fs = spectra[(zmet0, la)]
        m = (w >= 3000) & (w <= 12000)
        l, = ax.plot(w[m], fs[m], lw=0.8, label=f"FSPS logAge={la}")
        ax.plot(w[m], py[m], lw=0.8, ls="--", color=l.get_color())
        with np.errstate(divide="ignore", invalid="ignore"):
            res = np.where(fs > 0, (py - fs) / fs, np.nan)
        axr.plot(w[m], res[m], lw=0.7, color=l.get_color())
    ax.set_title(f"{combo}  {libs}  [Z/H]={zh0:+.2f}  "
                 f"(solid=FSPS, dashed=pyfsps)")
    ax.set_ylabel(r"$L_\nu$ [$L_\odot$/Hz/$M_\odot$]")
    ax.set_ylim(bottom=0); ax.legend(fontsize=8)
    axr.axhline(0, color="k", lw=0.5)
    axr.axhspan(-0.05, 0.05, color="k", alpha=0.07)
    axr.set_ylim(-0.2, 0.2)
    axr.set_ylabel("(py-FSPS)/FSPS"); axr.set_xlabel("Wavelength [Å]")
    fig.tight_layout()
    p = os.path.join(OUT, f"compare_{combo}.png")
    fig.savefig(p, dpi=140); plt.close(fig)
    print(f"  saved {p}")


if __name__ == "__main__":
    combos = sys.argv[1:] or list(COMBOS)
    all_rows = []
    for c in combos:
        all_rows += validate(c)
    # machine-readable summary
    import csv
    csv_path = os.path.join(OUT, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    print(f"\nwrote {csv_path}")
