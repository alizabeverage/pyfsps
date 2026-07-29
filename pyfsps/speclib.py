"""
speclib.py
----------
Read and interpolate the C3K theoretical stellar spectral library.

C3K (Conroy, van Dokkum & Choi 2016) provides model stellar atmospheres
computed with the ATLAS12/SYNTHE codes.  FSPS ships a downsampled version
on the BaSeL Teff/logg grid, one binary file per metallicity.

Grid dimensions:
  wavelength : 11,149 points  (100 – 10,000,000 Å, variable resolution)
  Teff       : 68 points      (log10 Teff from 3.30 to 4.70)
  logg       : 19 points      (logg from -1.02 to 5.50)
  metallicity: 11 files       (Z from 0.0001 to 0.0424)

Flux units:
  The spectra are stored as F_ν (flux per unit frequency), in units of
  L_sun / Hz, normalized at the stellar surface.  The peak of F_ν for a
  solar-type star (~5750 K) falls near ~8900 Å, consistent with Wien's law
  in frequency space.

Binary file format:
  Each .spectra.bin file is a Fortran direct-access unformatted file
  containing a single record of (nspec × nlogt × nlogg) float32 values,
  written in Fortran column-major order (wavelength index varies fastest,
  then Teff index, then logg index).

Usage:
  lib = C3KLibrary()                   # loads grids; spectra are lazy-loaded
  spec = lib.get_spectrum(5778, 4.44, Z=0.0134)  # nearest-neighbor lookup
"""

import os
import numpy as np


# Where FSPS lives (reads from the environment, same as the Fortran code)
SPS_HOME  = os.environ.get("SPS_HOME", "")
C3K_DIR   = os.path.join(SPS_HOME, "SPECTRA", "C3K")
MILES_DIR = os.path.join(SPS_HOME, "SPECTRA", "MILES")
BASEL_DIR = os.path.join(SPS_HOME, "SPECTRA", "BaSeL3.1")

# MILES_XSL hybrid empirical library (Meng Gu delivery).  Lives outside
# $SPS_HOME (research data, not part of the FSPS install); override with
# PYFSPS_MILES_XSL_DIR.
MILES_XSL_DIR = os.environ.get(
    "PYFSPS_MILES_XSL_DIR",
    os.path.expanduser("~/Research/models/empirical_library/MILES_XSL"))

# The specific C3K version shipped with FSPS (solar [α/Fe])
C3K_PREFIX = "c3k_afe+0.0"

# Grid dimensions (must match sps_vars.f90)
# NB: NLOGT and NLOGG are the same BaSeL grid for all libraries
NLOGT = 68      # number of Teff grid points
NLOGG = 19      # number of logg grid points

# Solar metallicity for MIST isochrones (Choi et al. 2016)
Z_SOLAR_MIST = 0.0142

# Solar metallicity for the C3K spectral library (Conroy, van Dokkum & Choi 2016)
# C3K uses Z_sol = 0.0134, distinct from MIST's 0.0142.  FSPS handles this by
# computing [Z/H] for the isochrone grid relative to zsol=0.0142 and [Z/H] for
# the spectral library relative to zsol_spec=0.0134, then interpolating at fixed
# [Z/H] — so MIST solar (ZH=0) maps exactly to the C3K solar file (Z=0.0134).
# Using the wrong reference (0.0142) here causes a 10% super-solar contamination
# at ZH=0.0, which is exactly what FSPS avoids.
Z_SOLAR_C3K = 0.0134

# Solar metallicity assumed by MILES / alf (Villaume et al. 2017)
Z_SOLAR_MILES = 0.0190

# Offset to add when converting from MIST [Z/H] (Asplund+09, Z_sol=0.0142) to the
# MILES/SPI [Z/H] convention (Z_sol=0.019).  Used so that an isochrone at MIST
# [Z/H]=0 (Z=0.0142) is assigned MILES/SPI spectra at the equivalent metallicity
# rather than the MILES solar grid point (Z=0.019).
# delta = log10(Z_SOLAR_MIST / Z_SOLAR_MILES) = log10(0.0142/0.019) ≈ −0.127 dex
# Consistent with Asplund+09 throughout, matching how alfalpha VCJ grids are built.
DELTA_ZH_MIST_TO_MILES = float(np.log10(Z_SOLAR_MIST / Z_SOLAR_MILES))  # ≈ −0.1265

# Offset from MIST protosolar (0.0142) to C3K/SPI photospheric (0.0134).
# VCJ apparently used Z_sol=0.0134 when converting MIST [Z/H] → SPI [Fe/H],
# so their "[Z/H]=0" SSPs use stellar parameters and spectra at Z=0.0134
# (photospheric solar), not Z=0.0142 (protosolar).  Applying this offset
# to both the isochrone and spectral library lookups aligns pyFSPS with VCJ.
# delta = log10(Z_SOLAR_MIST / Z_SOLAR_C3K) = log10(0.0142/0.0134) ≈ +0.025 dex
DELTA_ZH_PROTO_TO_PHOT = float(np.log10(Z_SOLAR_MIST / Z_SOLAR_C3K))   # ≈ +0.0252

# Backwards-compatible alias
Z_SOLAR = Z_SOLAR_C3K


class C3KLibrary:
    """
    Container for the C3K spectral library on disk.

    Grids are loaded immediately on construction; spectra for each metallicity
    are loaded on first access and cached so you only pay the I/O cost once.

    Attributes
    ----------
    wave : ndarray, shape (11149,)
        Wavelength array in Angstroms.
    logt_grid : ndarray, shape (68,)
        log10(Teff) values of the spectral grid.
    logg_grid : ndarray, shape (19,)
        logg values of the spectral grid.
    z_grid : ndarray, shape (11,)
        Absolute metallicity Z values available (one per binary file).
    zh_grid : ndarray, shape (11,)
        [Z/H] = log10(Z / Z_sun) for each metallicity file.
    """

    def __init__(self):
        self._check_paths()
        self.wave      = self._load_wavelengths()
        self.logt_grid = self._load_logt()
        self.logg_grid = self._load_logg()
        self.z_grid    = self._load_z_grid()
        self.zh_grid   = np.log10(self.z_grid / Z_SOLAR_C3K)

        # Cache for loaded spectra: key = index into z_grid, value = ndarray
        self._cache = {}

        print(f"C3K library ready.")
        print(f"  Wavelength: {self.wave[0]:.0f} – {self.wave[-1]:.0f} Å  ({len(self.wave)} points)")
        print(f"  Teff:  {10**self.logt_grid[0]:.0f} – {10**self.logt_grid[-1]:.0f} K  ({NLOGT} points)")
        print(f"  logg:  {self.logg_grid[0]:.2f} – {self.logg_grid[-1]:.2f}  ({NLOGG} points)")
        print(f"  [Z/H]: {self.zh_grid[0]:.2f} – {self.zh_grid[-1]:.2f}  ({len(self.z_grid)} metallicities)")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_spectrum(self, teff, logg, Z):
        """
        Return the spectrum closest to the requested stellar parameters.

        This uses nearest-neighbor lookup in all three dimensions (Teff, logg,
        metallicity).  Good enough to get started; bilinear interpolation
        comes in a later module.

        Parameters
        ----------
        teff : float
            Effective temperature in Kelvin.
        logg : float
            Surface gravity log10(g / cm s^-2).
        Z : float
            Absolute metallicity (e.g. 0.0134 for near-solar).
            Use Z = Z_SOLAR * 10**zh if you have [Z/H].

        Returns
        -------
        ndarray, shape (11149,)
            F_ν spectrum in L_sun / Hz at the stellar surface.
        """
        i_t = self._nearest(self.logt_grid, np.log10(teff))
        i_g = self._nearest(self.logg_grid, logg)
        i_z = self._nearest(self.z_grid, Z)

        spectra = self._load_metallicity(i_z)
        return spectra[i_g, i_t, :]

    def get_logt_index(self, teff):
        """Return the nearest grid index for a given Teff (in Kelvin)."""
        return self._nearest(self.logt_grid, np.log10(teff))

    def get_logg_index(self, logg):
        """Return the nearest grid index for a given logg."""
        return self._nearest(self.logg_grid, logg)

    def get_z_index(self, Z):
        """Return the nearest metallicity file index for a given Z."""
        return self._nearest(self.z_grid, Z)

    # ------------------------------------------------------------------
    # Loading helpers (called once, results cached)
    # ------------------------------------------------------------------

    def _load_metallicity(self, i_z):
        """
        Load spectra for metallicity index i_z from disk, or return cached copy.

        Returns
        -------
        ndarray, shape (NLOGG, NLOGT, NSPEC)
            spectra[i_logg, i_logt, :] is the spectrum for that grid point.
        """
        if i_z in self._cache:
            return self._cache[i_z]

        z_str  = f"{self.z_grid[i_z]:.4f}"
        path   = os.path.join(C3K_DIR, f"{C3K_PREFIX}_z{z_str}.spectra.bin")

        raw    = np.fromfile(path, dtype=np.float32)

        # The Fortran file is written as speclib(nspec, nlogt, nlogg) in
        # column-major order, so the flat array is laid out as:
        #   [all wavelengths for logt=0,logg=0],
        #   [all wavelengths for logt=1,logg=0], ...
        # Reshaping to (NLOGG, NLOGT, NSPEC) in C order reproduces that layout.
        nspec   = len(self.wave)
        spectra = raw.reshape((NLOGG, NLOGT, nspec))

        self._cache[i_z] = spectra
        return spectra

    def _load_wavelengths(self):
        path = os.path.join(C3K_DIR, f"{C3K_PREFIX}.lambda")
        return np.loadtxt(path)

    def _load_logt(self):
        path = os.path.join(BASEL_DIR, "basel_logt.dat")
        return np.loadtxt(path)

    def _load_logg(self):
        path = os.path.join(BASEL_DIR, "basel_logg.dat")
        return np.loadtxt(path)

    def _load_z_grid(self):
        path = os.path.join(C3K_DIR, "zlegend.dat")
        return np.loadtxt(path)

    def _check_paths(self):
        if not SPS_HOME:
            raise EnvironmentError(
                "SPS_HOME environment variable is not set. Point it at your "
                "FSPS installation, e.g.  export SPS_HOME=/path/to/fsps"
            )
        if not os.path.isdir(C3K_DIR):
            raise FileNotFoundError(f"C3K directory not found: {C3K_DIR}")

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _nearest(grid, value):
        """Return the index of the grid point closest to value."""
        return int(np.argmin(np.abs(grid - value)))


# ---------------------------------------------------------------------------
# MILES library
# ---------------------------------------------------------------------------

class MILESLibrary:
    """
    Container for the MILES empirical stellar spectral library as shipped
    with FSPS (interpolated onto the BaSeL Teff/logg grid).

    Binary format is identical to C3KLibrary: Fortran direct-access float32,
    shape (NLOGG, NLOGT, NSPEC) per metallicity file.

    Grid dimensions
    ---------------
    wavelength : 5994 points (same BaSeL wavelength axis; MILES data live
                 in the optical, ~3500–7500 Å; outside that range the
                 spectra are zero or extrapolated)
    Teff       : 68 points  (same BaSeL logt grid as C3K)
    logg       : 19 points  (same BaSeL logg grid as C3K)
    metallicity: 5 files    [Z/H] ≈ −1.38, −0.73, −0.29, 0.0, +0.20
                            (Z_sun = 0.019 convention)
    """

    NSPEC = 5994

    def __init__(self):
        if not os.environ.get("SPS_HOME"):
            raise EnvironmentError("SPS_HOME is not set.")
        if not os.path.isdir(MILES_DIR):
            raise FileNotFoundError(f"MILES directory not found: {MILES_DIR}")

        self.wave      = np.loadtxt(os.path.join(MILES_DIR, "miles.lambda"))
        self.logt_grid = np.loadtxt(os.path.join(BASEL_DIR, "basel_logt.dat"))
        self.logg_grid = np.loadtxt(os.path.join(BASEL_DIR, "basel_logg.dat"))
        self.z_grid    = np.loadtxt(os.path.join(MILES_DIR, "zlegend.dat"))
        self.zh_grid   = np.log10(self.z_grid / Z_SOLAR_MILES)
        self.delta_zh  = 0.0   # label matching: MIST [Z/H]=0 → MILES [Z/H]=0 (matches VCJ)
        self._cache    = {}

        print("MILES library ready.")
        print(f"  Wavelength: {self.wave[0]:.0f} – {self.wave[-1]:.0f} Å  ({self.NSPEC} points)")
        print(f"  Teff:  {10**self.logt_grid[0]:.0f} – {10**self.logt_grid[-1]:.0f} K  ({NLOGT} points)")
        print(f"  logg:  {self.logg_grid[0]:.2f} – {self.logg_grid[-1]:.2f}  ({NLOGG} points)")
        print(f"  [Z/H]: {self.zh_grid[0]:.2f} – {self.zh_grid[-1]:.2f}  ({len(self.z_grid)} metallicities)")

    def get_spectrum(self, teff, logg, Z):
        """
        Return the MILES spectrum nearest to (teff, logg, Z).

        Parameters
        ----------
        teff : float   Effective temperature [K]
        logg : float   log10(g / cm s⁻²)
        Z    : float   Absolute metallicity (Z_sun = 0.019)

        Returns
        -------
        ndarray (5994,)  F_ν in L_sun / Hz at stellar surface
        """
        i_t = int(np.argmin(np.abs(self.logt_grid - np.log10(teff))))
        i_g = int(np.argmin(np.abs(self.logg_grid - logg)))
        i_z = int(np.argmin(np.abs(self.z_grid    - Z)))
        return self._load_metallicity(i_z)[i_g, i_t, :]

    def _load_metallicity(self, i_z):
        if i_z in self._cache:
            return self._cache[i_z]
        zstype = f"{self.z_grid[i_z]:.4f}"
        path   = os.path.join(MILES_DIR, f"imiles_z{zstype}.spectra.bin")
        raw    = np.fromfile(path, dtype=np.float32)
        specs  = raw.reshape((NLOGG, NLOGT, self.NSPEC))
        self._cache[i_z] = specs
        return specs


# ---------------------------------------------------------------------------
# SPI / VCJ library (Villaume, Conroy & Johnson 2017)
# ---------------------------------------------------------------------------

class SPILibrary:
    """
    VCJ/SPI empirical stellar spectral library (Villaume et al. 2017a).

    Uses polynomial interpolation in Teff / logg / [Fe/H] space, fitted to
    MILES (optical, 3500–7500 Å) + Extended IRTF (NIR, 7500–25000 Å) empirical
    stellar spectra.

    This class tabulates the SPI polynomial on the same BaSeL Teff/logg grid
    used by C3KLibrary and MILESLibrary so that it can be used as a drop-in
    replacement in build_ssp / getspec.py with no downstream changes.

    Normalization
    -------------
    VCJ trained SPI on spectra normalized by each star's bolometric luminosity,
    so the polynomial outputs F_ν / L_bol [1/Hz].  The attribute
    `lbol_normalized = True` signals getspec.py to scale each stellar spectrum
    by L_bol (= 10^logl × L_sun) rather than by the C3K (4π)² R² / L_sun
    surface-flux convention.

    For out-of-bounds stars (C3K fallback) we convert to the same units via:
        (F_ν / L_bol) = 4π × F_ν_surface / (σ_SB × T⁴)
    which is mass-independent and exact within Stefan-Boltzmann.

    Outside the SPI stellar parameter bounds, the C3K spectrum is used
    directly as a fallback, pre-converted to Lbol-normalized units.

    Grid dimensions (output)
    ------------------------
    wavelength : SPI native grid (10456 points, 3600–25000 Å)
    Teff       : 68 BaSeL points (3.30 ≤ log Teff ≤ 4.70)
    logg       : 19 BaSeL points (−1.02 ≤ logg ≤ 5.50)
    metallicity: continuous [Fe/H] via SPI polynomial; discrete zh_grid
                 matches the MILES grid for compatibility.

    Note: UV coverage (<3600 Å) is not provided by SPI/IRTF.  Hot stars
    that dominate in the UV (WMBasic, post-AGB) will have their UV flux
    zeroed on this grid.  For old populations (≥1 Gyr) this is negligible.

    Regime dispatch
    ---------------
    The five SPI polynomials (cool/warm dwarfs, cool/warm giants, hot stars)
    must be selected per star.  Two schemes are available via ``dispatch``:

    ``"vcj17"`` (default)
        The interpolation scheme published in Villaume+17 Table 1 ("Valid
        ranges for SPI interpolation"): dwarf/giant split at **log g = 3.5**,
        cool/warm boundary at 4000 K, hot stars for 6000-12000 K (log g < 5),
        hard boundaries, no blending.  (Table 1's dwarf/giant interpolating
        log g entries are transposed in print; the training ranges — warm
        dwarfs trained on log g 3.0-5.75, warm giants only up to 4.0 — fix
        the intended reading unambiguously.)

    ``"spigen"``
        The public SPI_Utils release dispatch (``Spectrum.from_coefficients``):
        dwarf/giant split at log g = 4.0 plus smooth Teff blends.  This
        differs from the published scheme in the log g 3.5-4.0 strip, where
        it hands turnoff/subgiant stars the giant-trained polynomials.
        Validated consequence (2026-07-28, see VALIDATION_SPI.md): a +2-3%
        blue continuum excess vs alf's VCJ SSPs at ages where the MSTO sits
        at 6000-6600 K (3-7 Gyr, [Z/H] >= 0).  Kept for comparison only.

    Parameters
    ----------
    c3k_lib : C3KLibrary, optional
        Pre-loaded C3K library used for calibration and fallback.  If None,
        a new C3KLibrary is created.
    dispatch : {"vcj17", "spigen"}, default "vcj17"
        Polynomial-regime selection scheme (see above).
    """

    # SPI stellar parameter limits
    TEFF_MIN =  2500.
    TEFF_MAX = 12000.

    # Stefan-Boltzmann constant [erg / (s · cm² · K⁴)]
    SIGMA_SB = 5.6704e-5

    # Signals getspec.py to use  L_ν = L_bol × ispec  instead of (4π)² R² / L_sun × ispec
    lbol_normalized = True

    def __init__(self, c3k_lib=None, miles_lib=None, dispatch="vcj17"):
        if dispatch not in ("vcj17", "spigen"):
            raise ValueError(f"dispatch must be 'vcj17' or 'spigen', got {dispatch!r}")
        self.dispatch = dispatch
        # ── load SPI polynomial (OPTIONAL external dependency) ────────────
        # SPILibrary needs the SPI interpolator `spigen`, which is NOT bundled
        # with pyfsps and NOT required for the MIST/Padova x C3K/MILES paths.
        try:
            from spigen.get_spi_spectrum import Spectrum as _SPI
        except ImportError as e:
            raise ImportError(
                "SPILibrary requires the external 'spigen' package (the SPI "
                "stellar interpolator, Villaume+2017), which is not part of "
                "pyfsps. Install it from https://github.com/villaume/SPI_Utils "
                "and put it on your PYTHONPATH. It is NOT needed for the "
                "validated C3KLibrary / MILESLibrary paths."
            ) from e
        self._spi = _SPI()

        # SPI native wave grid in Å (filter to >= 3600 Å)
        self._spi_ok   = self._spi.wave >= 0.36          # mask used by from_coefficients
        self._spi_wave = self._spi.wave[self._spi_ok] * 1e4   # 3600–25000 Å

        # ── Output wavelength grid = SPI native grid ─────────────────────
        self.wave  = self._spi_wave                       # 10456 pts, 3600–25000 Å
        self.NSPEC = len(self.wave)

        # ── BaSeL Teff/logg grids (same as C3K / MILES) ──────────────────
        self.logt_grid = np.loadtxt(os.path.join(BASEL_DIR, "basel_logt.dat"))
        self.logg_grid = np.loadtxt(os.path.join(BASEL_DIR, "basel_logg.dat"))

        # Metallicity grid: use the same 5-point MILES grid for compatibility
        self.z_grid  = np.loadtxt(os.path.join(MILES_DIR, "zlegend.dat"))
        self.zh_grid = np.log10(self.z_grid / Z_SOLAR_MILES)
        self.delta_zh = 0.0  # no correction: label-match MIST [Z/H]=0 → SPI [Fe/H]=0

        # ── C3K for fallback (stars outside SPI Teff bounds) ─────────────
        # C3K stores surface Eddington F_ν; we convert to Lbol-normalized
        # units (F_ν / L_bol = 4π F_ν_surface / σ_SB T⁴) when tabulating
        # the grid so everything is on the same scale as raw SPI output.
        self._c3k = c3k_lib if c3k_lib is not None else C3KLibrary()

        # Spectral cache: key = metallicity index, value = (NLOGG, NLOGT, NSPEC)
        self._cache = {}

        print("SPI (VCJ) library ready.")
        print(f"  Wave grid:  {self.wave[0]:.0f} – {self.wave[-1]:.0f} Å  ({self.NSPEC} pts)")
        print(f"  Teff:  {10**self.logt_grid[0]:.0f} – {10**self.logt_grid[-1]:.0f} K  ({NLOGT} pts)")
        print(f"  logg:  {self.logg_grid[0]:.2f} – {self.logg_grid[-1]:.2f}  ({NLOGG} pts)")
        print(f"  [Z/H]: {self.zh_grid[0]:.2f} – {self.zh_grid[-1]:.2f}  (continuous)")

    # ------------------------------------------------------------------
    # Public interface (matches C3KLibrary / MILESLibrary)
    # ------------------------------------------------------------------

    def get_spectrum(self, teff, logg, Z):
        """
        Return the Lbol-normalized F_ν spectrum for (teff, logg, Z).

        Uses SPI polynomial where possible; falls back to C3K converted to
        Lbol-normalized units otherwise.  Output is on the SPI native
        wavelength grid (3600–25000 Å) in units of F_ν / L_bol [1/Hz].

        Parameters
        ----------
        teff : float   Effective temperature [K]
        logg : float   log10(g / cm s⁻²)
        Z    : float   Absolute metallicity (Z_sun = 0.019)

        Returns
        -------
        ndarray (NSPEC,)  F_ν / L_bol [1/Hz] on the SPI wave grid
        """
        feh = np.log10(Z / Z_SOLAR_MILES)
        spec = self._spi_spectrum_fnu(teff, logg, feh)
        if spec is not None:
            return spec
        # Fallback: C3K converted to Lbol-normalized and interpolated onto SPI grid
        return self._c3k_to_lbol(teff, logg, Z)

    def _c3k_to_lbol(self, teff, logg, Z):
        """
        Return a C3K spectrum converted to Lbol-normalized units on the SPI wave grid.

        Conversion:  F_ν / L_bol = 4π × F_ν_surface / (σ_SB × T⁴)
        This relation is mass-independent (R² cancels) and follows directly
        from L_bol = 4πR²σT⁴ and L_ν = (4π)² R² × F_ν_surface / L_sun.
        """
        c3k_fnu = self._c3k.get_spectrum(teff, logg, Z)
        conv    = 4.0 * np.pi / (self.SIGMA_SB * teff**4)
        c3k_lbol = c3k_fnu * conv
        return np.interp(self.wave, self._c3k.wave, c3k_lbol, left=0., right=0.)

    def _load_metallicity(self, i_z):
        """
        Return spectra tabulated on the full BaSeL Teff/logg grid for
        metallicity index i_z.  Shape: (NLOGG, NLOGT, NSPEC).

        All entries are in Lbol-normalized units [F_ν / L_bol, 1/Hz]:
          - SPI-valid stars: raw polynomial output
          - Out-of-bounds:   C3K converted via  4π F_ν_surface / (σ_SB T⁴)
        Results are cached after first computation.
        """
        if i_z in self._cache:
            return self._cache[i_z]

        zh  = self.zh_grid[i_z]
        Z   = self.z_grid[i_z]
        feh = zh   # [Z/H] ≈ [Fe/H] at solar alpha

        print(f"  Tabulating SPI grid at [Z/H]={zh:.2f} "
              f"({NLOGG}×{NLOGT} grid points) …")

        spectra = np.zeros((NLOGG, NLOGT, self.NSPEC), dtype=np.float32)

        for i_g, logg_val in enumerate(self.logg_grid):
            for i_t, logt_val in enumerate(self.logt_grid):
                teff = 10.**logt_val
                spec = self._spi_spectrum_fnu(teff, logg_val, feh)
                if spec is not None:
                    spectra[i_g, i_t, :] = spec
                else:
                    # Fallback: C3K in Lbol-normalized units on SPI wave grid
                    spectra[i_g, i_t, :] = self._c3k_to_lbol(teff, logg_val, Z)

        self._cache[i_z] = spectra
        return spectra

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _spi_spectrum_fnu(self, teff, logg, feh):
        """
        Evaluate SPI polynomial and return raw output on the SPI wave grid.

        The SPI polynomial was trained on spectra normalized by each star's
        bolometric luminosity, so the output is F_ν / L_bol [1/Hz].
        No additional calibration is applied; the caller (getspec.py Branch 5)
        scales by L_bol = 10^logl to recover L_ν [L_sun/Hz].

        Returns None if parameters are outside SPI bounds or the fit fails.
        """
        if not (self.TEFF_MIN <= teff <= self.TEFF_MAX):
            return None

        try:
            if self.dispatch == "vcj17":
                spi_fnu = self._vcj17_flux(teff, logg, feh)
                if spi_fnu is None:
                    return None
            else:
                spi_fnu = self._spi.from_coefficients(teff, logg, feh)['flux']
        except Exception:
            return None

        if np.all(spi_fnu == 0) or np.any(~np.isfinite(spi_fnu)):
            return None

        return spi_fnu

    def _vcj17_flux(self, teff, logg, feh):
        """
        Evaluate the SPI polynomials per the Villaume+17 Table 1 scheme.

        Regime selection (hard boundaries, no blending):
          - dwarf/giant split at log g = 3.5
          - 2500-4000 K : cool dwarfs / cool giants
          - 4000-6000 K : warm dwarfs / warm giants
          - 6000-12000 K: hot stars (log g < 5; denser stars -> C3K fallback)

        Evaluation uses the same input conditioning as the public spigen
        ``from_coefficients`` (Teff clamped to >= 2800 K, log g normalization
        from the raw value) so the two dispatch modes differ ONLY in regime
        selection.  Returns the flux on the >= 3600 A wave grid, or None for
        parameters the scheme does not cover (caller falls back to C3K).
        """
        S = self._spi
        t2, g2 = teff, logg
        if t2 <= 2800.:
            t2 = 2800.
        if g2 < -0.5:
            g2 = -0.5
        lt = np.log10(t2) - 3.7617     # normalized to solar, as in spigen
        lg = logg - 4.44               # raw logg, matching spigen

        if t2 >= 6000.:
            if g2 >= 5.0:
                return None            # outside Table 1 hot-star range
            flux = S.hot_stars(feh, lt, lg)
        elif g2 > 3.5:                 # dwarfs
            flux = (S.warm_dwarfs(feh, lt, lg) if t2 >= 4000.
                    else S.cool_dwarfs(feh, lt, lg))
        else:                          # giants
            flux = (S.warm_giants(feh, lt, lg) if t2 >= 4000.
                    else S.cool_giants(feh, lt, lg))

        return flux[self._spi_ok]


# ---------------------------------------------------------------------------
# CWC library (Conroy, Weinberg & Choi — theoretical, in-house)
# ---------------------------------------------------------------------------

class CWCLibrary:
    """
    CWC theoretical stellar spectral library loaded from an HDF5 file.

    The HDF5 file contains spectra for a grid of (Teff, logg) points at one
    or more element abundance variations.  For SSP building, only the "solar"
    baseline spectra (element='solar', dX=0.0) are used.

    Flux convention
    ---------------
    Spectra are stored as F_ν in legacy C3K-compatible units (L_sun / Hz at
    the stellar surface), so lbol_normalized = False and getspec.py scales
    to luminosity via L_ν = (4π)² R² / L_sun × F_ν_surface.

    Metallicity
    -----------
    Currently only feh=0.0 is available.  The library advertises a single
    zh_grid = [0.0] and interp_speclib_to_zh short-circuits for single-Z libs.

    Attributes
    ----------
    wave      : ndarray (M,)         — wavelength in Angstroms
    logt_grid : ndarray (NLOGT,)     — log10(Teff) of the CWC native grid
    logg_grid : ndarray (NLOGG,)     — logg of the CWC native grid
    zh_grid   : ndarray (1,)         — [Z/H] values available (currently [0.0])
    z_grid    : ndarray (1,)         — absolute Z values (dummy, for interface compat)
    delta_zh  : float                — 0.0 (label matching)
    lbol_normalized : bool           — False (C3K-style surface flux)
    """

    lbol_normalized = False

    def __init__(self, h5_path, element='solar', dX=0.0):
        """
        Parameters
        ----------
        h5_path : str
            Path to the CWC HDF5 file.
        element : str
            Which element grid to use as the base (default 'solar').
            E.g. 'Mg', 'Ca', 'Si', 'Ti'.
        dX : float
            Abundance variation for that element (e.g. +0.3).
            Ignored when element='solar' (always dX=0.0).
        """
        import h5py

        self.element = element
        self.dX      = float(dX) if element != 'solar' else 0.0

        with h5py.File(h5_path, 'r') as f:
            self.wave      = f['wavelengths'][...].astype(np.float64)
            all_spectra    = f['spectra'][...]       # (N, M) float32
            all_params     = f['parameters'][...]    # structured array

        self.NSPEC = len(self.wave)

        # ── Select the requested element/dX grid ─────────────────────────────
        elem_b     = element.encode('utf-8')
        solar_mask = (all_params['element'] == elem_b) & \
                     (np.abs(all_params['dX'] - self.dX) < 1e-4)
        solar_params  = all_params[solar_mask]
        solar_spectra = all_spectra[solar_mask]

        n_solar = solar_mask.sum()
        if n_solar == 0:
            available = [(p['element'].decode(), float(p['dX']))
                         for p in all_params[::max(1, len(all_params)//20)]]
            raise ValueError(
                f"No spectra found for element='{element}', dX={dX:.1f} in {h5_path}.\n"
                f"Available (element, dX) pairs include: "
                f"{sorted(set((e.decode(), float(d)) for e,d in zip(all_params['element'], all_params['dX'])))}"
            )

        # ── Build native Teff/logg grids ──────────────────────────────────────
        self.logt_grid = np.unique(solar_params['logt'])
        self.logg_grid = np.unique(solar_params['logg'])
        NLOGT = len(self.logt_grid)
        NLOGG = len(self.logg_grid)

        # ── Tabulate on (NLOGG, NLOGT, NSPEC) grid; zeros = missing ──────────
        logt_to_i = {float(t): i for i, t in enumerate(self.logt_grid)}
        logg_to_i = {float(g): i for i, g in enumerate(self.logg_grid)}

        grid = np.zeros((NLOGG, NLOGT, self.NSPEC), dtype=np.float32)
        for k in range(n_solar):
            it = logt_to_i.get(float(solar_params['logt'][k]))
            ig = logg_to_i.get(float(solar_params['logg'][k]))
            if it is not None and ig is not None:
                grid[ig, it, :] = solar_spectra[k]

        # Cache: key = metallicity index (only 0 for now)
        self._cache   = {0: grid}

        # ── Metallicity interface (single feh=0.0 for now) ────────────────────
        self.zh_grid  = np.array([0.0])
        self.z_grid   = np.array([0.019])   # dummy for interface compatibility
        self.delta_zh = 0.0

        # ── Store element-variation spectra for future response functions ──────
        self._all_params  = all_params
        self._all_spectra = all_spectra

        label = 'solar' if element == 'solar' else f'{element}{dX:+.1f}'
        print("CWC library ready.")
        print(f"  Wave:  {self.wave[0]:.0f} – {self.wave[-1]:.0f} Å  ({self.NSPEC} pts)")
        print(f"  Teff:  {10**self.logt_grid[0]:.0f} – {10**self.logt_grid[-1]:.0f} K  ({NLOGT} pts)")
        print(f"  logg:  {self.logg_grid[0]:.1f} – {self.logg_grid[-1]:.1f}  ({NLOGG} pts)")
        print(f"  Grid:  {n_solar} / {NLOGT * NLOGG} points filled  [{label}]")
        elems = np.unique(all_params['element'])
        dxs   = np.unique(all_params['dX'])
        print(f"  Available: elements={[e.decode() for e in elems]}, dX={list(dxs)}")

    def _load_metallicity(self, i_z):
        """Return the (NLOGG, NLOGT, NSPEC) grid for metallicity index i_z."""
        return self._cache.get(i_z, self._cache[0])


# ---------------------------------------------------------------------------
# MILES_XSL hybrid empirical library (Meng Gu delivery)
# ---------------------------------------------------------------------------

class MilesXslLibrary:
    """
    MILES+XSL hybrid empirical stellar spectral library (Meng Gu), delivered
    as a C3K-container FSPS ``HYBRID`` grid.

    Structurally a sibling of ``C3KLibrary`` / ``MILESLibrary``: one Fortran
    direct-access float32 binary per [Fe/H], each a single record of shape
    ``(NLOGG, NLOGT, NSPEC)`` in C order (Fortran wrote ``speclib(nspec,nlogt,
    nlogg)`` column-major).  ``lbol_normalized = False``, so build_ssp routes
    it through getspec Branch 5 (bilinear in log Teff / logg, then the
    ``(4π)²R²/L_sun`` surface-flux scaling) exactly like C3K/MILES — no SPI
    direct-eval path.

    Grid (from the delivered files; asserted against the README on load)
    -------------------------------------------------------------------
    wavelength : 8835 points, 1500–25000 Å, **vacuum**.  Piecewise log-λ
                 sampling: 300 km/s/pix below 3000 Å, 50 km/s/pix 3000-10000 Å,
                 300 km/s/pix above 10000 Å.
    Teff       : 80 points, 2500–50000 K   (logt.dat, column 0 = log10 Teff)
    logg       : 14 points, −1.0 … +5.5    (logg.dat)
    metallicity: 13 files,  [Fe/H] = −2.50 … +0.50 (Δ0.25), α/Fe = 0.0 only

    Resolution / comparison floor
    -----------------------------
    The ``.res`` file is 100.0 km/s at **every** pixel — the FSPS ``.res``
    convention is σ_v [km/s], so these spectra are pre-smoothed to a constant
    σ = 100 km/s in velocity (the alf ``.s100`` convention).  **This is a hard
    comparison floor: nothing built from this library can be compared below
    σ = 100 km/s.**  A σ = 100 km/s target therefore requires *zero* extra
    smoothing (quadrature subtraction gives 0); ``assert_no_extra_smoothing``
    checks that rather than assuming it.  Do NOT run this library through the
    SPI ``smooth_spi`` chain (its MILES 2.54 Å / IRTF 4.0 Å FWHM constants are
    wrong here and would double-count the broadening).

    Metallicity convention
    ----------------------
    The README specifies ``zsol_spec = 0.0134`` and ``Z = 10**[Fe/H] * 0.0134``
    — the C3K photospheric solar scale, NOT MILES/alf's 0.019.  So the file
    labels ARE [Z/H] on this library's own solar scale, and ``delta_zh = 0``
    (label matching): a MIST [Z/H]=0 isochrone maps to the [Fe/H]=0 file
    exactly.  This is the same argument C3KLibrary uses (both on Z_sol=0.0134);
    see the module-level ``Z_SOLAR_C3K`` note.

    Flux units
    ----------
    Surface F_ν in L_sun/Hz (C3K convention), so ``lbol_normalized = False``.
    """

    # Grid dimensions declared by the README (checked against the files).
    NLOGT = 80
    NLOGG = 14
    NSPEC = 8835

    # Native resolution: constant σ_v in km/s (the .res convention).
    RES_SIGMA_KMS = 100.0

    # Surface F_ν, not Lbol-normalized → getspec Branch 5 C3K/MILES scaling.
    lbol_normalized = False

    # This grid has partial-coverage corners: the hot + low-gravity cells are
    # populated only in the UV (1500-3600 Å) and zeroed redward.  Signals
    # getspec Branch 5 to blend per-wavelength over nonzero corners only, so a
    # UV-only corner never contaminates the optical/NIR of a bracketed star.
    # (C3K/MILES leave this False and keep FSPS's naive zero-blend.)
    partial_coverage = True

    def __init__(self, data_dir=None):
        self.data_dir = data_dir or MILES_XSL_DIR
        if not os.path.isdir(self.data_dir):
            raise FileNotFoundError(
                f"MILES_XSL directory not found: {self.data_dir}. "
                f"Set PYFSPS_MILES_XSL_DIR or pass data_dir=..."
            )

        # Teff/logg grids from the library's OWN axis files (not BaSeL).
        self.logt_grid = np.loadtxt(os.path.join(self.data_dir, "logt.dat"))[:, 0]
        self.logg_grid = np.loadtxt(os.path.join(self.data_dir, "logg.dat"))
        self.wave      = np.loadtxt(os.path.join(self.data_dir, "miles_xsl.wave"))

        # 13 [Fe/H] file labels.  Because zsol_spec = 0.0134 (README), these
        # labels are already [Z/H] on this library's solar scale, so:
        #   zh_grid = labels          (used by interp_speclib_to_zh)
        #   z_grid  = 10**labels * 0.0134   (absolute Z)
        #   delta_zh = 0              (label matching, C3K-style)
        self.zh_grid  = np.loadtxt(os.path.join(self.data_dir, "miles_xsl_zlegend.dat"))
        self.z_grid   = 10.0 ** self.zh_grid * Z_SOLAR_C3K
        self.delta_zh = 0.0

        # Native resolution profile: σ_v [km/s] per pixel from the .res file.
        self.res_wave      = self.wave
        self.res_sigma_kms = np.loadtxt(os.path.join(self.data_dir, "miles_xsl.res"))

        # --- Validate the delivered files against the README's declared shape ---
        assert self.logt_grid.size == self.NLOGT, \
            f"logt.dat has {self.logt_grid.size} rows, README says {self.NLOGT}"
        assert self.logg_grid.size == self.NLOGG, \
            f"logg.dat has {self.logg_grid.size} rows, README says {self.NLOGG}"
        assert self.wave.size == self.NSPEC, \
            f"wave has {self.wave.size} points, README says {self.NSPEC}"
        assert self.res_sigma_kms.size == self.NSPEC
        # The whole library is pre-smoothed to a single σ; if that ever stops
        # being true the comparison-floor logic below is invalid.
        assert np.allclose(self.res_sigma_kms, self.RES_SIGMA_KMS), \
            "miles_xsl.res is not uniformly 100 km/s — resolution handling assumes it is"

        self._cache = {}

        print("MILES_XSL (hybrid empirical) library ready.")
        print(f"  Wave:  {self.wave[0]:.0f} – {self.wave[-1]:.0f} Å  ({self.NSPEC} pts, vacuum)")
        print(f"  Teff:  {10**self.logt_grid[0]:.0f} – {10**self.logt_grid[-1]:.0f} K  ({self.NLOGT} pts)")
        print(f"  logg:  {self.logg_grid[0]:.2f} – {self.logg_grid[-1]:.2f}  ({self.NLOGG} pts)")
        print(f"  [Z/H]: {self.zh_grid[0]:.2f} – {self.zh_grid[-1]:.2f}  ({self.zh_grid.size} files, Z_sol=0.0134)")
        print(f"  Native σ: {self.RES_SIGMA_KMS:.0f} km/s constant (comparison floor)")

    # ------------------------------------------------------------------
    # Public interface (mirrors C3KLibrary)
    # ------------------------------------------------------------------

    def get_spectrum(self, teff, logg, Z):
        """Nearest-neighbor spectrum, F_ν [L_sun/Hz] at the stellar surface."""
        i_t = int(np.argmin(np.abs(self.logt_grid - np.log10(teff))))
        i_g = int(np.argmin(np.abs(self.logg_grid - logg)))
        i_z = int(np.argmin(np.abs(self.z_grid    - Z)))
        return self._load_metallicity(i_z)[i_g, i_t, :]

    def sigma_kms(self, wave=None):
        """
        Native resolution σ_v [km/s] on ``wave`` (default: native grid).
        Constant 100 km/s everywhere; provided for parity with
        ``postprocess.library_sigma_kms`` so the comparison chain can query it.
        """
        if wave is None:
            return self.res_wave, self.res_sigma_kms
        return np.interp(wave, self.res_wave, self.res_sigma_kms)

    def assert_no_extra_smoothing(self, target_sigma_kms):
        """
        Guard for the comparison chain: assert that smoothing this library to
        ``target_sigma_kms`` needs zero extra broadening (quadrature
        subtraction of the native 100 km/s ≤ 0).  Fails loudly instead of
        silently degrading if someone asks for a sub-100 km/s comparison.
        """
        extra_sq = target_sigma_kms**2 - self.RES_SIGMA_KMS**2
        assert extra_sq <= 1e-6, (
            f"target σ={target_sigma_kms} km/s is below the MILES_XSL native "
            f"σ={self.RES_SIGMA_KMS} km/s floor (extra²={extra_sq:.3g}); "
            f"this library cannot be sharpened."
        )
        return 0.0

    def _load_metallicity(self, i_z):
        """Load and cache the (NLOGG, NLOGT, NSPEC) grid for [Fe/H] index i_z."""
        if i_z in self._cache:
            return self._cache[i_z]
        label = f"{self.zh_grid[i_z]:+.2f}"      # e.g. '+0.00', '-2.50'
        path  = os.path.join(self.data_dir,
                             f"miles_xsl_feh{label}_afe+0.0.spec.bin")
        raw   = np.fromfile(path, dtype="<f4")
        specs = raw.reshape((self.NLOGG, self.NLOGT, self.NSPEC))
        self._cache[i_z] = specs
        return specs


if __name__ == "__main__":
    """
    Demo: load the library and plot a few spectra of different stellar types.
    Run with: uv run python speclib.py
    """
    import matplotlib.pyplot as plt

    lib = C3KLibrary()

    # A few representative stellar types to plot
    stars = [
        {"label": "O star  (Teff=35000K, logg=4.0)", "teff": 35000, "logg": 4.0},
        {"label": "A star  (Teff=9000K,  logg=4.0)", "teff":  9000, "logg": 4.0},
        {"label": "Sun     (Teff=5778K,  logg=4.44)","teff":  5778, "logg": 4.44},
        {"label": "K giant (Teff=4500K,  logg=2.0)", "teff":  4500, "logg": 2.0},
        {"label": "M dwarf (Teff=3200K,  logg=5.0)", "teff":  3200, "logg": 5.0},
    ]

    fig, axes = plt.subplots(len(stars), 1, figsize=(9, 10), sharex=True)

    for ax, star in zip(axes, stars):
        spec = lib.get_spectrum(star["teff"], star["logg"], Z=Z_SOLAR)

        # Plot only the optical/NIR range for clarity
        opt = (lib.wave >= 3000) & (lib.wave <= 10000)
        ax.plot(lib.wave[opt], spec[opt], lw=0.8)
        ax.set_ylabel(r"F$_\nu$")
        ax.set_title(star["label"], fontsize=9, loc="left")
        ax.set_ylim(bottom=0)

    axes[-1].set_xlabel("Wavelength (Å)")
    fig.suptitle("C3K spectra — solar metallicity, nearest-neighbor lookup", y=1.01)
    plt.tight_layout()
    plt.savefig("c3k_spectra.png", dpi=150, bbox_inches="tight")
    print("\nPlot saved to c3k_spectra.png")

    # Quick sanity check: compare peak wavelength to Wien's law
    print("\nSanity check — F_nu peak vs Wien's law in frequency space:")
    print(f"{'Star':<15} {'Peak λ (Å)':>12} {'Wien λ_nu (Å)':>14}")
    print("-" * 43)
    for star in stars:
        spec = lib.get_spectrum(star["teff"], star["logg"], Z=Z_SOLAR)
        peak_wave = lib.wave[np.argmax(spec)]
        # Wien's law in frequency: nu_max = 5.879e10 * T → lambda = c/nu_max
        wien_wave = (3e18 / (5.879e10 * star["teff"]))  # in Angstroms
        name = star["label"].split()[0]
        print(f"{name:<15} {peak_wave:>12.0f} {wien_wave:>14.0f}")
