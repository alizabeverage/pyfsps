"""
ssp.py
------
Build a Simple Stellar Population (SSP) spectrum by integrating an isochrone
weighted by an IMF against a stellar spectral library.

====================================================================
VALIDATED CORE — DO NOT MODIFY without re-running the full validation.
This module (with getspec.py, isochrones.py, speclib.py, imf.py) reproduces
FSPS SSPs to <1% across {MIST,Padova} x {C3K,MILES} with dlogL_bol = 0.
The MOD_GB levers (agb/dell/delt/pagb/redgb/tpagb_norm_type) and agb_dust are
exact no-ops at their defaults; changing a default is a deliberate physics
choice (see pyfsps.reference), not a bug fix.  Regression:
    python tests/validation/run_all_validation.py
====================================================================

This reproduces the core of the FSPS routine ssp_gen.f90 + getspec.f90 in
Python, using the same physical constants, the same bilinear interpolation
scheme, and the same IMF normalization convention.

The output spectrum is in units of L_sun / Hz per solar mass of stars formed.

Key design choices that match FSPS exactly:
  1. IMF weights are the integral of ξ(m) over each mass bin, normalized so
     that the sum over bins of w_i * m_i^{current} = 1 M_sun.  This uses
     the +10 trick from imf_weight.f90 (normalize by ∫ m·ξ(m) dm, not ∫ ξ dm).
  2. Surface gravity log(g) is *recomputed* from Stefan-Boltzmann given
     (mact, L, Teff), not taken directly from the isochrone logg column.
     FSPS does this so that modifications to AGB logt/logl stay self-consistent.
  3. Spectra are bilinearly interpolated in (log Teff, loggi) space, then
     scaled to luminosity as L_nu = (4π)^2 * R^2 / L_sun * F_nu_surface.
  4. The spectral library metallicity grid (C3K, Z_sun=0.0134) is interpolated
     onto the isochrone metallicity (MIST, Z_sun=0.0142) in log Z/Z_sun space,
     with the interpolation done in log10(flux) space.

Usage:
  import pyfsps
  lib  = pyfsps.C3KLibrary()
  isoc = pyfsps.MISTIsochrones()
  wave, spec, m_living, lbol = pyfsps.build_ssp(zh=0.0, log_age=10.0, lib=lib, isoc=isoc)
"""

import numpy as np
from scipy.integrate import quad

from .isochrones import filter_phases, get_isochrone_set
from .imf import IMF_FUNCTIONS, RAW_IMF_FUNCTIONS, M_LOW, M_HIGH
from .speclib import C3KLibrary, MILESLibrary
from .getspec import SpecLibraries, get_star_spectrum as _getspec


# -----------------------------------------------------------------------
# Physical constants — must match sps_vars.f90 exactly
# -----------------------------------------------------------------------

GSIG4PI = 1.0 / 4.13e10   # G * 4π * σ_SB * M_sun / L_sun  [cgs]
MSUN    = 1.989e33          # solar mass [g]
LSUN    = 3.839e33          # solar luminosity [erg/s]
NEWTON  = 6.67428e-8        # gravitational constant [cm^3 g^-1 s^-2]

# Solar metallicity assumed by C3K (differs from MIST's 0.0142)
C3K_ZSOLAR = 0.0134

# Tiny floor to avoid log(0) when interpolating in log flux space
TINY = 1e-70


# -----------------------------------------------------------------------
# Step 1 — IMF weights
# -----------------------------------------------------------------------

def imf_weights(mini, imf_name, m_low=M_LOW, m_high=M_HIGH):
    """
    Compute the IMF weight for each isochrone mass point.

    Each weight w_i is the integral of ξ(m) over the mass bin centered on
    mini[i], where bin boundaries are the midpoints between adjacent mass
    points.  The weights are then normalized so that

        Σ_i  w_i  =  1 / <m>

    where <m> = ∫ m·ξ(m) dm  (the mean mass), i.e. 1 solar mass of stars
    contributes a total weight of 1.  This matches the normalization in
    FSPS's imf_weight.f90 (the +10 trick that integrates m·ξ(m)).

    Parameters
    ----------
    mini : array of float
        Initial stellar masses in solar masses, sorted ascending.
    imf_name : str
        Which IMF to use: 'kroupa', 'chabrier', or 'salpeter'.
    m_low, m_high : float
        IMF lower and upper mass limits.  Defaults match FSPS (0.08, 120 M_sun).

    Returns
    -------
    weights : ndarray, same shape as mini
        IMF weight for each mass point. Zero for points outside [m_low, m_high].
    """
    # Use the raw (unnormalized) IMF — safe to call with a single mass point
    # inside scipy.quad, unlike the normalized versions which need N>=2 points.
    raw_imf = RAW_IMF_FUNCTIONS[imf_name]

    n = len(mini)
    weights = np.zeros(n)

    for i in range(n):
        if mini[i] < m_low or mini[i] > m_high:
            continue

        # Left bin boundary: midpoint to previous point, or the lower limit
        m1 = 0.5 * (mini[i] + mini[i-1]) if i > 0 else m_low * 0.99
        # Right bin boundary: midpoint to next point, or this point itself
        m2 = 0.5 * (mini[i] + mini[i+1]) if i < n-1 else mini[i]

        if m2 <= m1:
            continue

        # Integrate ξ(m) over [m1, m2] using Romberg-like adaptive quadrature
        weights[i], _ = quad(lambda m: raw_imf(np.array([m]))[0], m1, m2)

    # Normalize by ∫ m·ξ(m) dm  (the FSPS +10 trick from imf_weight.f90)
    # This ensures total initial mass = 1 M_sun
    mass_norm, _ = quad(
        lambda m: m * raw_imf(np.array([m]))[0], m_low, m_high
    )
    weights /= mass_norm

    return weights


# -----------------------------------------------------------------------
# Step 2 — Spectral library interpolated to one isochrone metallicity
# -----------------------------------------------------------------------

def interp_speclib_to_zh(lib, zh_mist):
    """
    Interpolate the C3K spectral library grid onto one MIST isochrone
    metallicity [Z/H], matching what FSPS does in sps_setup.f90.

    The interpolation is:
      - done in log(Z / Z_sun) space (as in FSPS)
      - linear between the two nearest C3K metallicity files
      - in log10(flux) space (also matching FSPS)
      - clamped so we never extrapolate beyond the C3K grid

    Parameters
    ----------
    lib : C3KLibrary
        The loaded spectral library.
    zh_mist : float
        [Z/H] of the MIST isochrone (e.g. 0.0 for solar).

    Returns
    -------
    speclib_z : ndarray, shape (NLOGG, NLOGT, NSPEC)
        Spectral library interpolated to this metallicity.
        Access as speclib_z[i_logg, i_logt, :] for a spectrum.
    """
    # Convert MIST [Z/H] to the library's own [Z/H] convention.
    #
    # C3K (Z_sol=0.0134) and MIST (Z_sol=0.0142) are close enough that we use
    # label matching — both call their solar point [Z/H]=0, so MIST solar hits
    # the C3K solar file exactly.  C3KLibrary has no delta_zh attribute.
    #
    # MILES/SPI use Z_sol=0.019 (Villaume+17 / Asplund+09 convention for
    # the empirical library).  The alfalpha VCJ SSPs are internally consistent
    # with Asplund+09 throughout, so MIST [Z/H]=0 (Z=0.0142) should map to the
    # MILES/SPI spectrum at Z=0.0142, not the MILES solar (Z=0.019).
    # MILES/SPILibrary expose delta_zh = log10(0.0142/0.019) ≈ −0.127 for this.
    # Single-metallicity library (e.g. CWC at feh=0.0 only) — no interpolation needed
    if len(lib.zh_grid) == 1:
        return lib._load_metallicity(0).astype(np.float64)

    delta_zh  = getattr(lib, 'delta_zh', 0.0)
    log_z_iso = zh_mist + delta_zh   # [Z/H] in library's own convention
    log_z_lib = lib.zh_grid          # [Z/H] relative to library Z_sol (pre-computed)

    # Find bracketing indices, clamped to avoid extrapolation
    i1 = int(np.searchsorted(log_z_lib, log_z_iso, side='right')) - 1
    i1 = np.clip(i1, 0, len(lib.z_grid) - 2)
    i2 = i1 + 1

    # Interpolation fraction (0 → use i1 fully, 1 → use i2 fully)
    dz = (log_z_iso - log_z_lib[i1]) / (log_z_lib[i2] - log_z_lib[i1])
    dz = np.clip(dz, 0.0, 1.0)   # no extrapolation

    # Load the two bracketing metallicity grids (lazy cache in C3KLibrary)
    spec1 = lib._load_metallicity(i1).astype(np.float64)
    spec2 = lib._load_metallicity(i2).astype(np.float64)

    # Interpolate in log10(flux) space, same as FSPS
    log_interp = (1 - dz) * np.log10(spec1 + TINY) + dz * np.log10(spec2 + TINY)
    return 10**log_interp


# -----------------------------------------------------------------------
# Step 3 — Single-star spectrum
# -----------------------------------------------------------------------

def _recompute_logg(mact, logl, logt):
    """
    Recompute log10(g) from Stefan-Boltzmann, matching FSPS's getspec.f90.

    FSPS recomputes logg rather than using the isochrone logg column so that
    any modifications to AGB Teff/logl stay physically self-consistent.

    g = G * M * 4π * σ_SB * T^4 / L     [cgs]

    In log space (with M in M_sun, L in L_sun):
      log g = log(GSIG4PI) + log(M) - log(L) + 4*log(T)
            = log(GSIG4PI * M/L) + 4 * logt

    Parameters
    ----------
    mact : float  — current stellar mass [M_sun]
    logl : float  — log10(L / L_sun)
    logt : float  — log10(Teff / K)

    Returns
    -------
    loggi : float — log10(g / cm s^-2)
    """
    lbol = 10**logl
    return np.log10(GSIG4PI * mact / lbol) + 4.0 * logt


def _stellar_radius_sq(mact, loggi):
    """
    Compute stellar radius squared R^2 from mass and surface gravity.

    R^2 = G * M / g   [cm^2]

    Parameters
    ----------
    mact  : float — current mass [M_sun]
    loggi : float — log10(g) [cgs]

    Returns
    -------
    r2 : float — R^2 in cm^2
    """
    return mact * MSUN * NEWTON / (10**loggi)


def get_star_spectrum(mact, logl, logt, speclib_z, logt_grid, logg_grid):
    """
    Return the spectrum of one star, matching FSPS's getspec.f90.

    Steps:
      1. Recompute logg from Stefan-Boltzmann (not taken from isochrone).
      2. Compute R^2 from G*M/g.
      3. Bilinearly interpolate the spectral library in (logt, loggi) space.
      4. Scale: L_nu = (4π)^2 * R^2 / L_sun * F_nu_surface.

    Parameters
    ----------
    mact       : float — current mass [M_sun]
    logl       : float — log10(L / L_sun)
    logt       : float — log10(Teff / K)
    speclib_z  : ndarray, shape (NLOGG, NLOGT, NSPEC)
        Spectral library already interpolated to the right metallicity.
    logt_grid  : ndarray, shape (NLOGT,) — log10(Teff) grid of the library
    logg_grid  : ndarray, shape (NLOGG,) — logg grid of the library

    Returns
    -------
    spec : ndarray, shape (NSPEC,)
        Stellar spectrum in L_sun / Hz.
    """
    # Recompute logg from stellar physics (not from isochrone column)
    loggi = _recompute_logg(mact, logl, logt)

    # Stellar radius squared [cm^2]
    r2 = _stellar_radius_sq(mact, loggi)

    # Find bracketing indices in Teff and logg
    jlo = int(np.searchsorted(logt_grid, logt, side='right')) - 1
    jlo = np.clip(jlo, 0, len(logt_grid) - 2)

    klo = int(np.searchsorted(logg_grid, loggi, side='right')) - 1
    klo = np.clip(klo, 0, len(logg_grid) - 2)

    # Bilinear interpolation weights (t = fraction along Teff axis)
    t = (logt  - logt_grid[jlo]) / (logt_grid[jlo+1] - logt_grid[jlo])
    u = (loggi - logg_grid[klo]) / (logg_grid[klo+1] - logg_grid[klo])

    # Clamp to [0,1]: no extrapolation beyond the grid edges
    t = np.clip(t, 0.0, 1.0)
    u = np.clip(u, 0.0, 1.0)

    # Check for missing grid points (zero flux at 5000 Å is the FSPS sentinel)
    corners = np.array([
        speclib_z[klo,   jlo,   :],
        speclib_z[klo,   jlo+1, :],
        speclib_z[klo+1, jlo,   :],
        speclib_z[klo+1, jlo+1, :],
    ])
    all_zero = np.all(corners < TINY, axis=1)

    if np.all(all_zero):
        # Entire cell is missing — return zeros (FSPS sets flag=0 and skips)
        return np.zeros(speclib_z.shape[2])

    if np.any(all_zero):
        # Partial cell missing — use nearest available corner (FSPS crude hack)
        valid = corners[~all_zero]
        ispec = valid[0]
    else:
        # Normal bilinear interpolation (the main case)
        ispec = ((1-t)*(1-u) * speclib_z[klo,   jlo,   :] +
                    t *(1-u) * speclib_z[klo,   jlo+1, :] +
                    t *   u  * speclib_z[klo+1, jlo+1, :] +
                 (1-t)*   u  * speclib_z[klo+1, jlo,   :])

    # Scale surface specific flux to stellar luminosity [L_sun / Hz]
    # L_nu = (4π R)^2 / L_sun * F_nu_surface
    # The extra (4π) comes from the Eddington flux convention in the library;
    # see Collins 1989, pp 244-245 (as noted in FSPS getspec.f90).
    spec = (4.0 * np.pi)**2 * r2 / LSUN * ispec

    return spec


# -----------------------------------------------------------------------
# Step 4 — Full SSP integration
# -----------------------------------------------------------------------

def build_ssp(zh, log_age, lib, imf_name='kroupa',
              exclude_phases=None, libs=None, spi_agb=False, isoc=None,
              agb_dust=1.0, add_agb_dust_model=True,
              agb=1.0, dell=0.0, delt=0.0, pagb=1.0, redgb=1.0,
              tpagb_norm_type=None):
    """
    Build a Simple Stellar Population (SSP) spectrum.

    Integrates the isochrone at (zh, log_age) over an IMF, assigning a
    spectrum from the spectral library to each stellar mass point.  Matches
    the core loop of FSPS's ssp_gen.f90.

    Parameters
    ----------
    zh : float
        Isochrone metallicity [Z/H] on the chosen isochrone set's own scale.
        Any value is accepted; if it falls between grid points the two
        nearest isochrones are built and linearly interpolated (same as FSPS
        zcontinuous=1).  The grid used is ``isoc.zh_grid`` — MIST's for MIST,
        Padova's for Padova.
    log_age : float
        log10(age / yr).  Any value is accepted; interpolated between the
        set's grid ages if needed.
    lib : C3KLibrary
        Loaded spectral library (from speclib.py).
    imf_name : str
        Which IMF to use: 'kroupa', 'chabrier', or 'salpeter'.
    exclude_phases : list of int, optional
        Evolutionary phase codes to skip.  Default is None (all phases
        included).  E.g. [6] excludes post-AGB.
    isoc : IsochroneSet, str, or None
        Isochrone set, selected like a spectral library: pass an instance,
        e.g. ``isoc=PadovaIsochrones()`` or ``isoc=MISTIsochrones()``.  A
        name string (``"mist"``/``"padova"``) also works.  Default None ->
        MIST (unchanged from before this argument existed).
    agb_dust : float, default 1.0
        Scale on the circumstellar AGB dust optical depth (FSPS ``agb_dust``);
        0 disables it.  ``add_agb_dust_model`` (default True) is the on/off
        toggle.
    agb, dell, delt, pagb, redgb, tpagb_norm_type : TP-AGB / GB levers
        FSPS MOD_GB controls (defaults 1,0,0,1,1,<set default>) — all exact
        no-ops at their defaults.  See ``pyfsps.reference`` for the full table
        of effects and safe ranges.  Changing any of these alters the SSP
        (CORE), so it no longer matches the FSPS-default output.

    Returns
    -------
    wave : ndarray, shape (NSPEC,)
        Wavelength array in Angstroms [Å].
    spec_ssp : ndarray, shape (NSPEC,)
        SSP spectrum, L_nu in L_sun/Hz per solar mass FORMED.
    mass_living : float
        Living stellar mass [M_sun per M_sun formed] (remnants excluded — see
        ``pyfsps.ssp_masses`` for living/remnant/total).
    lbol : float
        log10 of total bolometric luminosity [L_sun per M_sun formed].

    Example
    -------
    >>> import pyfsps
    >>> lib, isoc = pyfsps.C3KLibrary(), pyfsps.MISTIsochrones()
    >>> wave, spec, m_living, lbol = pyfsps.build_ssp(0.0, 9.5, lib, isoc=isoc)
    """
    if imf_name not in RAW_IMF_FUNCTIONS:
        raise ValueError(f"imf_name must be one of {list(RAW_IMF_FUNCTIONS)}")

    # Resolve the isochrone set (default MIST).  All isochrone access — grid,
    # files, solar Z — goes through this object so MIST and Padova share one
    # code path.
    isoc = get_isochrone_set(isoc)
    zh_grid = isoc.zh_grid

    # delta_zh: library-specific offset between the user-facing [Z/H] and the
    # isochrone [Z/H].  All current libraries use label matching (delta_zh = 0):
    # C3K, MILES and SPI each call their own solar point [Z/H]=0, so a MIST
    # [Z/H]=0 isochrone maps to the library's solar grid point exactly.  See
    # SPILibrary.delta_zh in speclib.py.
    delta_zh = getattr(lib, 'delta_zh', 0.0)
    zh_iso   = zh + delta_zh   # [Z/H] used for isochrone & auxiliary libs

    # --- Metallicity interpolation: bracket zh_iso on the SET'S OWN grid ---
    if not np.any(np.isclose(zh_iso, zh_grid, atol=1e-6)):
        idx         = int(np.searchsorted(zh_grid, zh_iso))
        idx         = np.clip(idx, 1, len(zh_grid) - 1)
        zhi_lo, zhi_hi = zh_grid[idx - 1], zh_grid[idx]
        frac        = float(np.clip((zh_iso - zhi_lo) / (zhi_hi - zhi_lo), 0.0, 1.0))
        print(f"  [Z/H] interpolation ({isoc.name}): {zh:.4f} (iso={zh_iso:.4f}) → "
              f"{zhi_lo:.2f}×{1-frac:.3f} + {zhi_hi:.2f}×{frac:.3f}")
        if libs is None:
            libs = SpecLibraries(lib)
        # Convert bracketing iso-metallicities back to user-facing zh for recursion
        _lv = dict(agb=agb, dell=dell, delt=delt, pagb=pagb, redgb=redgb,
                   tpagb_norm_type=tpagb_norm_type)
        wave, s_lo, ml_lo, lb_lo = build_ssp(zhi_lo - delta_zh, log_age, lib, imf_name, exclude_phases, libs, spi_agb, isoc, agb_dust, add_agb_dust_model, **_lv)
        _,    s_hi, ml_hi, lb_hi = build_ssp(zhi_hi - delta_zh, log_age, lib, imf_name, exclude_phases, libs, spi_agb, isoc, agb_dust, add_agb_dust_model, **_lv)
        spec        = (1 - frac) * s_lo  + frac * s_hi
        mass_living = (1 - frac) * ml_lo + frac * ml_hi
        lbol        = float(np.log10((1 - frac) * 10**lb_lo + frac * 10**lb_hi + TINY))
        return wave, spec, mass_living, lbol

    # --- Load all spectral libraries (reuse if caller pre-loaded them) ---
    if libs is None:
        libs = SpecLibraries(lib)

    # --- Age interpolation: if log_age is not an exact grid point, bracket it ---
    all_isocs  = isoc.read_isochrone_file(zh_iso)  # isochrone at internal metallicity
    available  = np.array(sorted(all_isocs.keys()))

    if log_age in all_isocs:
        _ages = [log_age]
        _frac = 0.0
    else:
        idx = np.searchsorted(available, log_age)
        idx = np.clip(idx, 1, len(available) - 1)
        lo, hi = available[idx - 1], available[idx]
        _frac  = (log_age - lo) / (hi - lo)
        _ages  = [lo, hi]
        print(f"  Age interpolation: log(age)={log_age:.4f} → "
              f"{lo:.4f}×{1-_frac:.3f} + {hi:.4f}×{_frac:.3f}")

    # --- Interpolate speclib to this metallicity (done once) ---
    # interp_speclib_to_zh adds delta_zh internally, so pass user-facing zh.
    print(f"Interpolating {type(lib).__name__} to [Z/H]={zh:.2f} (iso={zh_iso:.4f}) ...")
    speclib_z = interp_speclib_to_zh(lib, zh)
    feh_lib   = zh_iso   # SPI direct-eval path: library [Z/H] = zh_iso

    # --- Interpolate WMBasic and O-rich AGB to this metallicity (done once) ---
    # The O-rich AGB Teff table is keyed off the isochrone's own solar Z, so
    # pass isoc.z_solar (MIST 0.0142 vs Padova 0.019) instead of hardcoding MIST.
    wmbasic_z    = libs.wmbasic_at_zh(zh_iso)
    orich_logt_z = libs.orich_logt_at_zh(zh_iso, z_solar=isoc.z_solar)

    def _sum_one_age(age):
        isod = all_isocs[age]
        if exclude_phases is not None:
            isod = filter_phases(isod, exclude_phases=exclude_phases)
        mini    = isod["mini"]
        weights = imf_weights(mini, imf_name)
        # FSPS MOD_GB: TP-AGB/GB levers (Padova TP-AGB renorm + agb/dell/delt/
        # pagb/redgb).  Returns modified weights and logl/logt (dell/delt and
        # tpagb_norm_type=1 shift luminosity/temperature -> the spectrum).
        weights, mlogl, mlogt = isoc.mod_gb(
            weights, isod["phase"], isod["logl"], isod["logt"], age, zh_iso,
            agb=agb, dell=dell, delt=delt, pagb=pagb, redgb=redgb,
            tpagb_norm_type=tpagb_norm_type)
        print(f"  Summing {len(isod)} mass points (log age={age:.4f}) ...")
        spec = np.zeros(len(lib.wave))
        for j in range(len(isod)):
            w = weights[j]
            if w == 0.0:
                continue
            star   = isod[j]
            spec_j = _getspec(
                mact         = float(star["mact"]),
                logl         = float(mlogl[j]),
                logt         = float(mlogt[j]),
                phase        = float(star["phase"]),
                ffco         = float(star["composition"]),
                speclib_z    = speclib_z,
                libs         = libs,
                orich_logt_z = orich_logt_z,
                wmbasic_z    = wmbasic_z,
                feh          = feh_lib,
                spi_agb      = spi_agb,
            )
            # FSPS ADD_AGB_DUST: circumstellar dust on AGB stars (phase 4 & 5)
            if (add_agb_dust_model and agb_dust > 0.0
                    and star["phase"] in (4.0, 5.0)):
                spec_j = libs.add_agb_dust(
                    spec_j, agb_dust, float(star["mact"]), float(mlogt[j]),
                    float(mlogl[j]), float(star["logg"]),
                    float(star["composition"]))
            spec += w * spec_j
        ml   = float(np.sum(weights * isod["mact"]))
        lb   = float(np.log10(np.sum(weights * 10**mlogl) + TINY))
        return spec, ml, lb

    # --- Build SSP(s) and interpolate if needed ---
    if len(_ages) == 1:
        spec_ssp, mass_living, lbol = _sum_one_age(_ages[0])
    else:
        s0, ml0, lb0 = _sum_one_age(_ages[0])
        s1, ml1, lb1 = _sum_one_age(_ages[1])
        spec_ssp    = (1 - _frac) * s0   + _frac * s1
        mass_living = (1 - _frac) * ml0  + _frac * ml1
        lbol        = float(np.log10(
                        (1 - _frac) * 10**lb0 + _frac * 10**lb1 + TINY))

    return lib.wave, spec_ssp, mass_living, lbol


# -----------------------------------------------------------------------
# Step 5 — SSP grid over age at fixed metallicity
# -----------------------------------------------------------------------

def build_ssp_grid(zh, log_ages=None, lib=None, imf_name='kroupa',
                   exclude_phases=None, log_age_min=7.5, log_age_max=10.2,
                   isoc=None, spi_agb=False, agb_dust=1.0,
                   add_agb_dust_model=True,
                   agb=1.0, dell=0.0, delt=0.0, pagb=1.0, redgb=1.0,
                   tpagb_norm_type=None):
    """
    Build SSP spectra for a range of ages at a single metallicity.

    Expensive setup (spectral library interpolation, AGB libraries) is done
    once and shared across all ages.  The per-age cost is then just:
      - IMF weight computation (scipy.quad over mass points)
      - Spectrum summation loop

    Parameters
    ----------
    zh : float
        Isochrone metallicity [Z/H].
    log_ages : array-like of float, optional
        Ages to compute (log10 yr).  If None, all ages in the MIST file
        between log_age_min and log_age_max are used.
    lib : C3KLibrary, optional
        Pre-loaded spectral library.  One is created if not provided.
    imf_name : str
        'kroupa', 'chabrier', or 'salpeter'.
    exclude_phases : list of int, optional
        Phase codes to skip.
    log_age_min, log_age_max : float
        Age range filter applied when log_ages=None.
    isoc : IsochroneSet, str, or None
        Isochrone set (default MIST), same selector as build_ssp.
    spi_agb : bool
        Passed through to getspec (skip empirical AGB when using SPI).

    Returns
    -------
    wave : ndarray, shape (NSPEC,)
        Wavelength array in Angstroms.
    specs : ndarray, shape (N_ages, NSPEC)
        SSP spectra in L_sun / Hz per M_sun formed.
    ages_out : ndarray, shape (N_ages,)
        log10(age / yr) for each spectrum.
    mass_living : ndarray, shape (N_ages,)
        Surviving stellar mass per M_sun formed.
    lbol : ndarray, shape (N_ages,)
        log10(bolometric luminosity / L_sun) per M_sun formed.
    """
    from .isochrones import filter_phases as _filter

    if lib is None:
        lib = C3KLibrary()

    # Resolve isochrone set (default MIST), same as build_ssp.
    isoc = get_isochrone_set(isoc)
    zh_grid = isoc.zh_grid

    delta_zh = getattr(lib, 'delta_zh', 0.0)
    zh_iso   = zh + delta_zh

    # --- Metallicity interpolation for build_ssp_grid (bracket on the set's grid) ---
    if not np.any(np.isclose(zh_iso, zh_grid, atol=1e-6)):
        idx         = int(np.searchsorted(zh_grid, zh_iso))
        idx         = np.clip(idx, 1, len(zh_grid) - 1)
        zhi_lo, zhi_hi = zh_grid[idx - 1], zh_grid[idx]
        frac        = float(np.clip((zh_iso - zhi_lo) / (zhi_hi - zhi_lo), 0.0, 1.0))
        print(f"  [Z/H] interpolation ({isoc.name}): {zh:.4f} (iso={zh_iso:.4f}) → "
              f"{zhi_lo:.2f}×{1-frac:.3f} + {zhi_hi:.2f}×{frac:.3f}")
        _lv = dict(agb=agb, dell=dell, delt=delt, pagb=pagb, redgb=redgb,
                   tpagb_norm_type=tpagb_norm_type)
        wave, s_lo, ages_out, ml_lo, lb_lo = build_ssp_grid(
            zhi_lo - delta_zh, log_ages, lib, imf_name, exclude_phases, log_age_min, log_age_max, isoc, spi_agb, agb_dust, add_agb_dust_model, **_lv)
        _,    s_hi, _,        ml_hi, lb_hi = build_ssp_grid(
            zhi_hi - delta_zh, log_ages, lib, imf_name, exclude_phases, log_age_min, log_age_max, isoc, spi_agb, agb_dust, add_agb_dust_model, **_lv)
        specs       = (1 - frac) * s_lo  + frac * s_hi
        mass_living = (1 - frac) * ml_lo + frac * ml_hi
        lbol        = np.log10((1 - frac) * 10**lb_lo + frac * 10**lb_hi + TINY)
        return wave, specs, ages_out, mass_living, lbol

    lib_name = type(lib).__name__
    # --- One-time setup ---
    print(f"Setting up spectral libraries ({lib_name}) for [Z/H]={zh:.2f} (iso={zh_iso:.4f}) ...")
    libs = SpecLibraries(lib)
    speclib_z    = interp_speclib_to_zh(lib, zh)   # adds delta_zh internally
    feh_lib      = zh_iso
    wmbasic_z    = libs.wmbasic_at_zh(zh_iso)
    orich_logt_z = libs.orich_logt_at_zh(zh_iso, z_solar=isoc.z_solar)

    # --- Load all isochrones for this metallicity at once ---
    all_isocs = isoc.read_isochrone_file(zh_iso)
    available = np.array(sorted(all_isocs.keys()))

    if log_ages is None:
        ages_out = available[(available >= log_age_min) & (available <= log_age_max)]
    else:
        ages_out = np.array(sorted(log_ages))

    n_ages = len(ages_out)
    nspec  = len(lib.wave)

    specs       = np.zeros((n_ages, nspec))
    mass_living = np.zeros(n_ages)
    lbol        = np.zeros(n_ages)

    for k, log_age in enumerate(ages_out):
        print(f"  [{k+1}/{n_ages}] log(age)={log_age:.2f} ...", end=" ", flush=True)

        isod = all_isocs[log_age]
        if exclude_phases is not None:
            isod = _filter(isod, exclude_phases=exclude_phases)

        mini    = isod["mini"]
        weights = imf_weights(mini, imf_name)
        # FSPS MOD_GB: TP-AGB/GB levers (see build_ssp).  Modifies weights and
        # logl/logt (dell/delt/tpagb_norm_type=1 shift the spectrum).
        weights, mlogl, mlogt = isoc.mod_gb(
            weights, isod["phase"], isod["logl"], isod["logt"], log_age, zh_iso,
            agb=agb, dell=dell, delt=delt, pagb=pagb, redgb=redgb,
            tpagb_norm_type=tpagb_norm_type)

        spec_ssp = np.zeros(nspec)
        for j in range(len(isod)):
            w = weights[j]
            if w == 0.0:
                continue
            star   = isod[j]
            spec_j = _getspec(
                mact         = float(star["mact"]),
                logl         = float(mlogl[j]),
                logt         = float(mlogt[j]),
                phase        = float(star["phase"]),
                ffco         = float(star["composition"]),
                speclib_z    = speclib_z,
                libs         = libs,
                orich_logt_z = orich_logt_z,
                wmbasic_z    = wmbasic_z,
                feh          = feh_lib,
                spi_agb      = spi_agb,
            )
            # FSPS ADD_AGB_DUST: circumstellar dust on AGB stars (phase 4 & 5)
            if (add_agb_dust_model and agb_dust > 0.0
                    and star["phase"] in (4.0, 5.0)):
                spec_j = libs.add_agb_dust(
                    spec_j, agb_dust, float(star["mact"]), float(mlogt[j]),
                    float(mlogl[j]), float(star["logg"]),
                    float(star["composition"]))
            spec_ssp += w * spec_j

        specs[k]       = spec_ssp
        mass_living[k] = float(np.sum(weights * isod["mact"]))
        lbol[k]        = float(np.log10(np.sum(weights * 10**mlogl) + TINY))
        print(f"lbol={lbol[k]:.3f}  M_living={mass_living[k]:.3f}")

    return lib.wave, specs, ages_out, mass_living, lbol


if __name__ == "__main__":
    """
    Demo: generate a 10 Gyr solar-metallicity SSP and plot it.
    Run with: uv run python ssp.py
    """
    import matplotlib.pyplot as plt
    import time

    lib = C3KLibrary()

    print("\nBuilding SSP: 10 Gyr, [Z/H]=0.0, Kroupa IMF ...")
    t0 = time.time()
    wave, spec_ssp, mass_living, lbol = build_ssp(
        zh=0.0, log_age=10.0, lib=lib, imf_name='kroupa'
    )
    print(f"Done in {time.time()-t0:.1f}s")
    print(f"  Living stellar mass: {mass_living:.3f} M_sun / M_sun formed")
    print(f"  log10(Lbol/Lsun):   {lbol:.3f}")

    # Plot in the optical range
    fig, ax = plt.subplots(figsize=(10, 4))
    opt = (wave >= 3000) & (wave <= 10000)
    ax.plot(wave[opt], spec_ssp[opt], lw=0.7, color="steelblue")
    ax.set_xlabel("Wavelength (Å)")
    ax.set_ylabel(r"$L_\nu$ [L$_\odot$ / Hz / M$_\odot$]")
    ax.set_title("SSP: 10 Gyr, [Z/H]=0.0, Kroupa IMF")
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig("ssp_spectrum.png", dpi=150)
    print("Plot saved to ssp_spectrum.png")
