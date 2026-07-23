"""
isochrones.py
-------------
Read and work with MIST isochrones stored in the FSPS format.

A MIST isochrone file contains many ages stacked in a single text file,
one metallicity per file. Each row is one stellar mass point on the isochrone.

Columns in the file:
  log_age   - log10 of stellar age in years
  mini      - initial mass (solar masses)
  mact      - current mass (after mass loss, solar masses)
  logl      - log10 luminosity (solar luminosities)
  logt      - log10 effective temperature (Kelvin)
  logg      - log10 surface gravity (cm/s^2)
  composition - composition parameter (not used here)
  phase     - evolutionary phase flag (see PHASE_NAMES below)
  logmdot   - log10 mass loss rate (solar masses/yr)

Evolutionary phase codes:
  -1 = pre main sequence (PMS)
   0 = main sequence (MS)
   2 = subgiant / red giant branch (RGB)
   3 = core helium burning (CHeB)
   4 = asymptotic giant branch (AGB)
   5 = post-AGB
   6 = white dwarf (WD)
"""

import os
import numpy as np

from .paths import isochrones_dir


# Human-readable names for the MIST phase codes.
# NOTE: corrected in Phase C.  The previous version mislabeled 4/5/6 as
# AGB/postAGB/WD.  The true FSPS-MIST convention — the one getspec.py relies on
# (phase==5 -> TP-AGB, phase==6 -> post-AGB) — is:
PHASE_NAMES = {
    -1: "PMS",       # pre-main-sequence
     0: "MS",        # main sequence
     2: "RGB",       # red giant branch
     3: "CHeB",      # core helium burning (red clump / horizontal branch)
     4: "EAGB",      # early asymptotic giant branch
     5: "TPAGB",     # thermally-pulsing AGB
     6: "postAGB",   # post-AGB
     9: "WR",        # Wolf-Rayet
}

# The FSPS MIST isochrone subdirectory name (resolved against $SPS_HOME at
# read time via paths.isochrones_dir, which fails loudly if SPS_HOME is unset).
MIST_SUBDIR = "MIST"

# Map from [Z/H] value to the filename suffix used by FSPS
# e.g. [Z/H] = -1.00 → "zm1.00", [Z/H] = +0.25 → "zp0.25"
ZH_TO_FILENAME = {
    -2.50: "zm2.50",
    -2.00: "zm2.00",
    -1.75: "zm1.75",
    -1.50: "zm1.50",
    -1.25: "zm1.25",
    -1.00: "zm1.00",
    -0.75: "zm0.75",
    -0.50: "zm0.50",
    -0.25: "zm0.25",
     0.00: "zp0.00",
     0.25: "zp0.25",
     0.50: "zp0.50",
}

# Solar metallicity assumed by MIST (Choi et al. 2016)
Z_SOLAR = 0.0142

# Available [Z/H] values as a sorted array (handy for interpolation later)
ZH_GRID = np.array(sorted(ZH_TO_FILENAME.keys()))

# Corresponding absolute metallicities Z = Z_sun * 10^[Z/H]
Z_GRID = Z_SOLAR * 10**ZH_GRID


def read_isochrone_file(zh):
    """
    Read all isochrones from a single MIST file for a given metallicity.

    Parameters
    ----------
    zh : float
        [Z/H] value. Must be one of the keys in ZH_TO_FILENAME.

    Returns
    -------
    dict
        A dictionary where each key is a log10(age) value and each value
        is a structured numpy array with the isochrone data for that age.
        Array fields: log_age, mini, mact, logl, logt, logg,
                      composition, phase, logmdot.
    """
    if zh not in ZH_TO_FILENAME:
        available = sorted(ZH_TO_FILENAME.keys())
        raise ValueError(
            f"[Z/H] = {zh} not available. Choose from: {available}"
        )

    # isochrones_dir() raises a clear EnvironmentError if SPS_HOME is unset.
    filename = os.path.join(isochrones_dir(MIST_SUBDIR),
                            f"isoc_{ZH_TO_FILENAME[zh]}.dat")
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Isochrone file not found: {filename}\n"
            f"Check that SPS_HOME is set correctly: {os.environ.get('SPS_HOME')}"
        )

    # Define the numpy dtype so each row has named fields
    dtype = np.dtype([
        ("log_age",     np.float64),
        ("mini",        np.float64),
        ("mact",        np.float64),
        ("logl",        np.float64),
        ("logt",        np.float64),
        ("logg",        np.float64),
        ("composition", np.float64),
        ("phase",       np.float64),
        ("logmdot",     np.float64),
    ])

    # Read the whole file, skipping the header line (starts with #)
    data = np.loadtxt(filename, dtype=dtype, comments="#")

    # Split into separate isochrones by age
    # All rows with the same log_age value belong to one isochrone
    unique_ages = np.unique(data["log_age"])
    isochrones = {}
    for log_age in unique_ages:
        mask = data["log_age"] == log_age
        isochrones[log_age] = data[mask]

    return isochrones


def get_isochrone(zh, log_age):
    """
    Get a single isochrone for a specific metallicity and age.

    Parameters
    ----------
    zh : float
        [Z/H] metallicity. Must be one of the values in ZH_TO_FILENAME.
    log_age : float
        log10(age in years). Must match one of the ages in the file exactly.

    Returns
    -------
    numpy structured array
        One row per mass point. Fields: log_age, mini, mact, logl,
        logt, logg, composition, phase, logmdot.
    """
    all_isocs = read_isochrone_file(zh)

    if log_age not in all_isocs:
        available = sorted(all_isocs.keys())
        raise ValueError(
            f"log_age = {log_age} not found. "
            f"Available range: {available[0]:.2f} to {available[-1]:.2f}"
        )

    return all_isocs[log_age]


def filter_phases(isoc, phases=None, exclude_phases=None):
    """
    Select or remove specific evolutionary phases from an isochrone.

    Parameters
    ----------
    isoc : numpy structured array
        Output from get_isochrone().
    phases : list of int, optional
        If given, keep only these phase codes. E.g. [0, 2] keeps MS and RGB.
    exclude_phases : list of int, optional
        If given, remove these phase codes. E.g. [6] removes white dwarfs.

    Returns
    -------
    numpy structured array
        Filtered isochrone.
    """
    if phases is not None:
        mask = np.isin(isoc["phase"], phases)
        return isoc[mask]
    if exclude_phases is not None:
        mask = ~np.isin(isoc["phase"], exclude_phases)
        return isoc[mask]
    return isoc


# =====================================================================
# Isochrone-set classes
# ---------------------------------------------------------------------
# Selection mirrors the spectral-library pattern: instantiate an
# isochrone-set object and pass it to build_ssp(..., isoc=<obj>), just
# like you pass lib=<C3KLibrary()>.  Default is MISTIsochrones().
#
# Every set exposes the same interface consumed by ssp.py / getspec.py:
#   .z_solar                     absolute solar Z for THIS set's [Z/H] scale
#   .zh_grid                     sorted [Z/H] grid on disk (its OWN grid)
#   .read_isochrone_file(zh)     -> {log_age: structured array}
#   .get_isochrone(zh, log_age)  -> one structured array
#   .phase_names                 {code: label} for THIS set's convention
#
# The structured array always carries the same fields the pipeline uses:
#   mini, mact, logl, logt, logg, composition, phase   (+ logmdot for MIST)
# so ssp.py and getspec.py consume every set identically.
# =====================================================================

# Column layouts on disk.  MIST files carry a 9th column (log mdot); the
# Girardi/Padova and PARSEC files stop at phase (8 columns).  FSPS reads
# them with exactly this distinction (sps_setup.f90: mist reads lmdot,
# everything else sets lmdot = -99).
_DTYPE_9COL = np.dtype([
    ("log_age", np.float64), ("mini", np.float64), ("mact", np.float64),
    ("logl", np.float64), ("logt", np.float64), ("logg", np.float64),
    ("composition", np.float64), ("phase", np.float64), ("logmdot", np.float64),
])
_DTYPE_8COL = np.dtype([
    ("log_age", np.float64), ("mini", np.float64), ("mact", np.float64),
    ("logl", np.float64), ("logt", np.float64), ("logg", np.float64),
    ("composition", np.float64), ("phase", np.float64),
])


class IsochroneSet:
    """
    Base class for an FSPS isochrone set read directly from ``$SPS_HOME``.

    Subclasses set the class attributes below and (optionally) override
    :meth:`_filename`.  The read/interpolate machinery is shared.

    Attributes
    ----------
    name : str
        Short identifier (e.g. ``"mist"``, ``"padova"``).
    subdir : str
        Path under ``$SPS_HOME/ISOCHRONES`` (e.g. ``"MIST"``).
    z_solar : float
        Absolute solar metallicity defining this set's ``[Z/H]`` scale.
    dtype : np.dtype
        On-disk column layout (``_DTYPE_9COL`` or ``_DTYPE_8COL``).
    phase_names : dict
        Map of numeric phase code -> human label for this set.
    """

    name = None
    subdir = None
    z_solar = None
    dtype = _DTYPE_8COL
    phase_names = {}
    tpagb_norm_type = 0     # FSPS MOD_GB TP-AGB renorm scheme (0 = none)

    def __init__(self):
        if self.subdir is None or self.z_solar is None:
            raise TypeError("Instantiate MISTIsochrones or PadovaIsochrones, "
                            "not the IsochroneSet base class.")
        self.z_grid  = self._read_zlegend()                 # absolute Z on disk
        self.zh_grid = np.log10(self.z_grid / self.z_solar) # this set's own grid

    # -- directory / files -------------------------------------------------
    def _dir(self):
        """Resolve the isochrone directory (raises if SPS_HOME unset)."""
        return isochrones_dir(self.subdir)

    def _read_zlegend(self):
        """Read the absolute-Z grid this set ships (its ``zlegend.dat``)."""
        return np.atleast_1d(np.loadtxt(os.path.join(self._dir(), "zlegend.dat")))

    def _filename(self, z):
        """Return the isochrone filename for absolute metallicity ``z``."""
        return f"isoc_z{z:.4f}.dat"

    # -- reading -----------------------------------------------------------
    def _zh_to_z(self, zh):
        """Snap a requested [Z/H] to the nearest grid Z (must be on-grid)."""
        i = int(np.argmin(np.abs(self.zh_grid - zh)))
        if abs(self.zh_grid[i] - zh) > 1e-6:
            raise ValueError(
                f"[Z/H]={zh} is not on the {self.name} grid. "
                f"Nearest available: {self.zh_grid[i]:.4f} "
                f"(grid: {np.round(self.zh_grid, 3).tolist()}). "
                f"build_ssp brackets onto this grid, so pass an on-grid value "
                f"or let build_ssp interpolate."
            )
        return self.z_grid[i]

    def read_isochrone_file(self, zh):
        """
        Read every age in this set's file at (on-grid) ``[Z/H]=zh``.

        Returns ``{log_age: structured array}``.  Fields are those in
        :attr:`dtype`; all sets include mini/mact/logl/logt/logg/composition/
        phase so the SSP builder is agnostic to the source.
        """
        z = self._zh_to_z(zh)
        path = os.path.join(self._dir(), self._filename(z))
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{self.name} isochrone file not found: {path}\n"
                f"Check SPS_HOME: {os.environ.get('SPS_HOME')}"
            )
        data = np.loadtxt(path, dtype=self.dtype, comments="#")
        self._validate_phases(data, path)
        out = {}
        for log_age in np.unique(data["log_age"]):
            out[log_age] = data[data["log_age"] == log_age]
        return out

    def get_isochrone(self, zh, log_age):
        """Return the single isochrone at (``zh``, ``log_age``)."""
        allisoc = self.read_isochrone_file(zh)
        if log_age not in allisoc:
            av = sorted(allisoc)
            raise ValueError(f"log_age={log_age} not found for {self.name}. "
                             f"Range: {av[0]:.2f}–{av[-1]:.2f}")
        return allisoc[log_age]

    def _validate_phases(self, data, path):
        """
        Assert the file's phase codes are all known for this set.

        This is the safety net for the phase convention: rather than silently
        remapping, we confirm the shipped codes are exactly the ones
        getspec.py already understands (5=TP-AGB, 6=post-AGB, ...).  An
        unexpected code means the on-disk convention differs from what the
        pipeline assumes and would need explicit handling.
        """
        seen = set(np.unique(data["phase"]).astype(int).tolist())
        unknown = seen - set(self.phase_names)
        if unknown:
            raise ValueError(
                f"{self.name}: unexpected phase code(s) {sorted(unknown)} in "
                f"{os.path.basename(path)}; known codes are "
                f"{sorted(self.phase_names)}. getspec.py assumes the FSPS "
                f"numeric convention (5=TP-AGB, 6=post-AGB) — an unknown code "
                f"needs explicit mapping before use."
            )

    # -- post-IMF weight modification (FSPS MOD_GB) ------------------------
    def mod_gb(self, weights, phase, logl, logt, log_age, zh,
               agb=1.0, dell=0.0, delt=0.0, pagb=1.0, redgb=1.0,
               tpagb_norm_type=None):
        """
        Replicate FSPS MOD_GB (mod_gb.f90), applied per isochrone *after*
        imf_weight and *before* summing (ssp_gen.f90:177).  Returns
        ``(weights, logl, logt)`` as modified copies — some levers change the
        stellar luminosity/temperature (hence the spectrum), not just weights.

        The full lever set (FSPS defaults in parentheses; all no-ops at default
        except the Padova TP-AGB normalization):

          tpagb_norm_type : TP-AGB renorm, PADOVA ONLY.  0=off; 1=Conroy & Gunn
                            (2010) shifts logl,logt of phase-5; 2=Villaume,
                            Conroy & Johnson (2014) scales phase-5 weights.
                            (Padova default 2; None -> use the set's own default)
          agb   (1.0)  : phase-5 weight  *= agb            (all isochrone sets)
          dell  (0.0)  : phase-5 logl    += dell           (all sets)
          delt  (0.0)  : phase-5 logt    += delt           (all sets)
          pagb  (1.0)  : phase-6 weight  *= pagb           (all sets, if != 1)
          redgb (1.0)  : phase 2,3,4,5 weight *= redgb     (all sets)

        Parameters
        ----------
        weights, phase, logl, logt : ndarray  per isochrone point
        log_age : float   isochrone log10(age/yr)  (FSPS MOD_GB `age(t)`)
        zh      : float   [Z/H] of the population on THIS set's solar scale
                          (= log10(Z/Zsun); FSPS `LOG10(zlegend/zsol)`)
        """
        w  = np.asarray(weights, float).copy()
        ll = np.asarray(logl, float).copy()
        lt = np.asarray(logt, float).copy()
        phase = np.asarray(phase)
        ph5 = phase == 5.0

        if tpagb_norm_type is None:
            tpagb_norm_type = self.tpagb_norm_type

        # --- TP-AGB (phase 5) ---
        # Padova-only renormalization (FSPS gates on isoc_type=='pdva')
        if self.name == "padova" and tpagb_norm_type != 0 and ph5.any():
            if tpagb_norm_type == 2:
                twght = max(0.1, 10.0 ** (-1.0 + (log_age - 8.0) / 2.5))
                w[ph5] *= twght
            elif tpagb_norm_type == 1:
                age8, age91 = 8.0, 9.1
                if age8 < log_age < age91:
                    ll[ph5] += -1.0 + (log_age - 8.0) / 1.5
                    if zh < -0.25:
                        lt[ph5] += 0.10
                else:
                    ll[ph5] += -max(min(0.4, -zh), 0.2)
                    lt[ph5] += 0.1 - min((log_age - age91) / 1.5, 0.2)
        # weight/logl/logt levers on phase 5 (all sets)
        w[ph5]  *= agb
        ll[ph5] += dell
        lt[ph5] += delt

        # --- post-AGB (phase 6) ---
        if pagb != 1.0:
            w[phase == 6.0] *= pagb

        # --- RGB + red-clump/HB + E-AGB + TP-AGB (phases 2,3,4,5) ---
        if redgb != 1.0:
            w[np.isin(phase, (2.0, 3.0, 4.0, 5.0))] *= redgb

        return w, ll, lt


class MISTIsochrones(IsochroneSet):
    """
    MIST isochrones (Choi et al. 2016), the FSPS default.

    9-column files, ``[Z/H]``-labelled filenames (``isoc_zm1.00.dat``),
    Z_sun = 0.0142.  Phase convention: 0=MS, 2=RGB, 3=CHeB, 4=E-AGB,
    5=TP-AGB, 6=post-AGB, 9=WR (getspec.py's native convention).

    Behaviour is identical to the original module-level MIST reader; this
    class just wraps it behind the shared interface.
    """

    name = "mist"
    subdir = MIST_SUBDIR
    z_solar = Z_SOLAR          # 0.0142
    dtype = _DTYPE_9COL
    phase_names = dict(PHASE_NAMES)

    def __init__(self):
        # Use the historical [Z/H]-string grid so MIST reads byte-for-byte as
        # before (filenames like isoc_zm1.00.dat, not isoc_z<absZ>.dat).
        self.zh_grid = ZH_GRID.copy()
        self.z_grid  = Z_SOLAR * 10 ** self.zh_grid

    def read_isochrone_file(self, zh):
        # Snap to the nearest grid [Z/H] to absorb float noise (e.g. a zh
        # derived as log10(Z/Zsun) landing at -1.4999999971 instead of -1.5),
        # then delegate to the original, well-tested MIST reader for exact
        # parity.  Exact on-grid values are unchanged, so MIST output is
        # identical to before.
        i = int(np.argmin(np.abs(self.zh_grid - zh)))
        if abs(self.zh_grid[i] - zh) > 1e-6:
            raise ValueError(
                f"[Z/H]={zh} is not on the MIST grid "
                f"{np.round(self.zh_grid, 3).tolist()}."
            )
        return read_isochrone_file(float(self.zh_grid[i]))


class PadovaIsochrones(IsochroneSet):
    """
    Padova isochrones — the FSPS ``isoc_type='pdva'`` set, i.e. the
    Marigo & Girardi (2007/2008) tracks under
    ``$SPS_HOME/ISOCHRONES/Padova/Padova2007``.

    8-column files (no log-mdot), absolute-Z filenames (``isoc_z0.0190.dat``),
    Z_sun = 0.019 (Girardi/Marigo scale), its own 22-point Z grid.

    Phase convention (verified against the shipped files):
        0 = all pre-TP-AGB stars (MS, RGB, CHeB, E-AGB lumped together)
        5 = TP-AGB      (cool, luminous)   -> getspec Branch 2/3
        6 = post-AGB    (hot)              -> getspec Branch 1
        9 = Wolf-Rayet  (luminous, warm)   -> falls through to main library

    This is already exactly the numeric convention getspec.py expects, so no
    phase translation is applied — :meth:`_validate_phases` simply asserts it.
    """

    name = "padova"
    subdir = os.path.join("Padova", "Padova2007")
    z_solar = 0.019
    dtype = _DTYPE_8COL
    phase_names = {0: "pre-TPAGB", 5: "TPAGB", 6: "postAGB", 9: "WR"}
    tpagb_norm_type = 2     # FSPS default: Villaume, Conroy & Johnson (2014)
    # TP-AGB weighting is handled by the shared IsochroneSet.mod_gb (gated on
    # name=='padova'); no override needed here.


# Registry for the optional string-based selector (see build_ssp docstring).
ISOCHRONE_SETS = {"mist": MISTIsochrones, "padova": PadovaIsochrones}


def get_isochrone_set(isoc):
    """
    Normalize an ``isoc`` argument into an :class:`IsochroneSet` instance.

    Accepts an instance (returned as-is), a name string (``"mist"`` /
    ``"padova"``), or ``None`` (defaults to MIST).
    """
    if isoc is None:
        return MISTIsochrones()
    if isinstance(isoc, IsochroneSet):
        return isoc
    if isinstance(isoc, str):
        try:
            return ISOCHRONE_SETS[isoc.lower()]()
        except KeyError:
            raise ValueError(f"Unknown isochrone set '{isoc}'. "
                             f"Choose from {sorted(ISOCHRONE_SETS)} or pass an "
                             f"IsochroneSet instance.")
    raise TypeError(f"isoc must be None, a name, or an IsochroneSet; "
                    f"got {type(isoc).__name__}")


if __name__ == "__main__":
    """
    Quick demo: load a 10 Gyr solar-metallicity isochrone and print a summary.
    Run with: python isochrones.py
    """
    import matplotlib.pyplot as plt

    # Load a 10 Gyr isochrone at solar metallicity
    isoc = get_isochrone(zh=0.00, log_age=10.00)

    print(f"Loaded isochrone: log(age)=10.00, [Z/H]=0.00")
    print(f"Number of mass points: {len(isoc)}")
    print(f"Mass range: {isoc['mini'].min():.2f} - {isoc['mini'].max():.2f} Msun")
    print(f"Teff range: {10**isoc['logt'].min():.0f} - {10**isoc['logt'].max():.0f} K")
    print()

    # Print a summary of how many stars are in each phase
    print("Stars per evolutionary phase:")
    for phase_code, phase_name in PHASE_NAMES.items():
        n = np.sum(isoc["phase"] == phase_code)
        if n > 0:
            print(f"  {phase_name:8s} (phase={phase_code:2.0f}): {n} mass points")

    # Plot the HR diagram (temperature runs backwards on x-axis by convention)
    fig, ax = plt.subplots(figsize=(6, 7))

    # Color each phase differently so we can see the evolutionary stages
    phase_colors = {-1: "gray", 0: "steelblue", 2: "orange",
                     3: "red", 4: "darkred", 5: "purple", 6: "black"}

    for phase_code, phase_name in PHASE_NAMES.items():
        mask = isoc["phase"] == phase_code
        if mask.any():
            ax.plot(isoc["logt"][mask], isoc["logl"][mask],
                    ".", ms=3, color=phase_colors[phase_code],
                    label=phase_name)

    ax.set_xlabel("log$_{10}$(T$_{eff}$ / K)")
    ax.set_ylabel(r"log$_{10}$(L / L$_{\odot}$)")
    ax.set_title("MIST isochrone: 10 Gyr, [Z/H] = 0.00")
    ax.invert_xaxis()   # hot stars on the left, cool stars on the right
    ax.legend(markerscale=4, fontsize=9)
    plt.tight_layout()
    plt.savefig("isochrone_hr.png", dpi=150)
    print("\nHR diagram saved to isochrone_hr.png")
