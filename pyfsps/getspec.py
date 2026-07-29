"""
getspec.py
----------
VALIDATED CORE — do not modify without re-running the full validation
(see ssp.py).  Return the spectrum of a single star, dispatching to the correct
spectral library based on evolutionary phase — matching FSPS's getspec.f90.

FSPS uses four different spectral libraries depending on stellar phase:

  1. C3K (main library)
       Most stars: bilinear interpolation in (log Teff, log g)
       After: scale by (4π)² R² / L_sun

  2. O-rich TP-AGB  [phase=5, log Teff < 3.6, C/O ≤ 1]
       Empirical spectra from Lançon & Mouhcine (2002)
       Stored as F_lambda → converted to F_nu via  F_nu = F_lam * lam² / c
       After: multiply by lbol

  3. C-rich TP-AGB  [phase=5, log Teff < 3.6, C/O > 1]
       Synthetic spectra from Aringer et al. (2009)
       Stored as F_nu / L_bol (already normalized)
       After: multiply by lbol

  4. Post-AGB  [phase=6, log Teff ≥ 4.699]
       Non-LTE grid from Rauch (2003)
       Stored as L_nu / L_bol (already normalized to unity)
       After: multiply by lbol

This module loads all four libraries at import time (the C3K library is
passed in, the others are loaded here), then exposes a single function:

    get_star_spectrum(mact, logl, logt, phase, ffco, zh,
                      speclib_z, logt_grid, logg_grid, wave)

which replicates the dispatch logic in FSPS getspec.f90.
"""

import os
import numpy as np

from .paths import spectra_dir, sps_home

# Spectral subdirectory names under $SPS_HOME/SPECTRA.  Resolved at load time
# via paths.spectra_dir(), which fails loudly if SPS_HOME is unset.
AGB_SUBDIR = "AGB_spectra"
HOT_SUBDIR = "Hot_spectra"   # also holds the WMBasic hot-star grid

# Physical constants — must match sps_vars.f90
GSIG4PI = 1.0 / 4.13e10    # G * 4π * σ_SB * Msun / Lsun  [cgs]
MSUN    = 1.989e33           # solar mass [g]
LSUN    = 3.839e33           # solar luminosity [erg/s]
NEWTON  = 6.67428e-8         # gravitational constant [cm^3 g^-1 s^-2]
CLIGHT  = 2.9979e18          # speed of light [Å / s]
RSUN    = 6.955e10           # solar radius [cm]
YR2SC   = 3.15569e7          # seconds per year

# Circumstellar AGB dust (Villaume, Conroy & Johnson 2015) — DUSTY model grid
# lives in $SPS_HOME/dust/dusty (NOT under SPECTRA)
NTEFF_DAGB    = 6            # Teff nodes in the DUSTY grid
NTAU_DAGB     = 50           # tau_1um nodes (stored as log10)

# Solar metallicity used by the spectral library (C3K, AGB reference)
ZSOL_SPEC = 0.0134

# Phase + Teff thresholds that trigger each special library (from getspec.f90)
LOGT_PAGB_MIN  = 4.699   # log10(50,000 K) — triggers Rauch post-AGB
LOGT_AGB_MAX   = 3.6     # log10(~4000 K)  — triggers empirical AGB spectra

# WMBasic logg grid (hardcoded in sps_setup.f90, line: wmb_logg = (/3.5,4.0,4.5/))
WMB_LOGG = np.array([3.5, 4.0, 4.5])
# Number of Teff and logg points in WMBasic grid (from sps_vars.f90)
NDim_WMB_LOGT = 11
NDim_WMB_LOGG = 3

TINY = 1e-70


# -----------------------------------------------------------------------
# Load all special spectral libraries (called once at module import)
# -----------------------------------------------------------------------

def _load_wmbasic(wave_out):
    """
    Load WMBasic hot-star spectral library (Eldridge, via FSPS).

    Used for main-sequence stars (phase=0) hotter than ~25,000 K.
    Grid: 11 Teff values × 3 logg values × 12 metallicities.

    The spec files have one row per wavelength (5508 points):
      col 0          : wavelength [Å]
      cols 1..11     : F_nu/L_bol at logg=3.5, for all 11 Teff values
      cols 12..22    : F_nu/L_bol at logg=4.0
      cols 23..33    : F_nu/L_bol at logg=4.5

    Returns
    -------
    wmb_logt : ndarray (11,)   — log10(Teff) grid
    wmb_logg : ndarray (3,)    — logg grid [3.5, 4.0, 4.5]
    wmb_z    : ndarray (12,)   — absolute metallicity Z values
    wmb_spec : ndarray (12, n_wave, 11, 3)
               Spectra in F_nu/L_bol on wave_out, for each (Z, wave, Teff, logg).
    """
    wmb_dir = spectra_dir(HOT_SUBDIR)
    teff_file   = os.path.join(wmb_dir, "WMBASIC.teff")
    zlegend_file = os.path.join(wmb_dir, "WMBASIC_zlegend.dat")

    wmb_logt = np.loadtxt(teff_file)    # shape (11,), already in log10(Teff)
    wmb_z    = np.loadtxt(zlegend_file) # shape (12,), absolute Z values

    n_wave_out = len(wave_out)
    wmb_spec = np.zeros((len(wmb_z), n_wave_out, NDim_WMB_LOGT, NDim_WMB_LOGG))

    for iz, z_val in enumerate(wmb_z):
        fname = os.path.join(wmb_dir, f"WMBASIC_z{z_val:.4f}.spec")
        raw = np.loadtxt(fname)           # shape (5508, 34)
        wmb_lam = raw[:, 0]              # wavelength in Å

        # Unpack flux columns: logg index runs slowest in the file
        # cols 1..11 → logg=3.5; cols 12..22 → logg=4.0; cols 23..33 → logg=4.5
        for ig in range(NDim_WMB_LOGG):
            col_start = 1 + ig * NDim_WMB_LOGT
            col_end   = col_start + NDim_WMB_LOGT
            for it in range(NDim_WMB_LOGT):
                flux = raw[:, col_start + it]
                wmb_spec[iz, :, it, ig] = np.interp(
                    wave_out, wmb_lam, flux, left=0.0, right=0.0
                )

    return wmb_logt, WMB_LOGG, wmb_z, wmb_spec


def _load_orich_agb(wave_out):
    """
    Load O-rich AGB spectra (Lançon & Mouhcine 2002).

    The Teff grid varies with metallicity.  We store the full (22-Z, 9-Teff)
    Teff table; the caller interpolates to the right metallicity at runtime.

    Returns
    -------
    agb_logz : ndarray (22,)   — log10(Z/Z_sol_spec) values in the Teff table
    agb_teff : ndarray (22, 9) — Teff [K] at each (metallicity, spectral point)
    agb_spec : ndarray (9, N)  — spectra interpolated onto wave_out [F_lambda]
    """
    agb_dir = spectra_dir(AGB_SUBDIR)
    teff_file = os.path.join(agb_dir, "Orich.teff")
    spec_file = os.path.join(agb_dir, "Orich.spec")

    # Read Teff table: header = logZ/Zsol values, then rows = (color, Teff×22)
    with open(teff_file) as f:
        f.readline()                               # skip comment line
        logz_row  = np.array(f.readline().split(), dtype=float)  # 23 values: dummy + 22 logZ
        agb_logz  = logz_row[1:]                   # drop the dummy first column (9.99)
        teff_rows = []
        for line in f:
            vals = np.array(line.split(), dtype=float)
            teff_rows.append(vals[1:])             # drop color column, keep 22 Teffs
    agb_teff = np.array(teff_rows)                 # shape (9, 22)
    agb_teff = agb_teff.T                          # shape (22, 9): [metallicity, spectral point]

    # Read spectra: (wavelength, 9 flux columns) — F_lambda units
    raw = np.loadtxt(spec_file)                    # shape (6146, 10)
    agb_lam  = raw[:, 0]
    agb_flux = raw[:, 1:]                          # shape (6146, 9)

    # Interpolate each spectrum onto the output wavelength grid
    n_spec = agb_flux.shape[1]
    agb_spec = np.zeros((n_spec, len(wave_out)))
    for i in range(n_spec):
        agb_spec[i] = np.interp(wave_out, agb_lam, agb_flux[:, i],
                                left=0.0, right=0.0)

    return agb_logz, agb_teff, agb_spec


def _load_crich_agb(wave_out):
    """
    Load C-rich AGB spectra (Aringer et al. 2009).

    These are stored as F_nu / L_bol — multiply by lbol to get L_nu [L_sun/Hz].
    Teff grid is the same at all metallicities (no Z dependence).

    Returns
    -------
    agb_logt : ndarray (9,)   — log10(Teff) grid
    agb_spec : ndarray (9, N) — spectra on wave_out, in F_nu / L_bol
    """
    agb_dir = spectra_dir(AGB_SUBDIR)
    teff_file = os.path.join(agb_dir, "Crich_Aringer.teff")
    spec_file = os.path.join(agb_dir, "Crich_Aringer.spec")

    agb_teff = np.loadtxt(teff_file)      # shape (9,) — Teff in K
    agb_logt = np.log10(agb_teff)

    raw      = np.loadtxt(spec_file)      # shape (9032, 10)
    agb_lam  = raw[:, 0]
    agb_flux = raw[:, 1:]                 # shape (9032, 9)

    n_spec = agb_flux.shape[1]
    agb_spec = np.zeros((n_spec, len(wave_out)))
    for i in range(n_spec):
        agb_spec[i] = np.interp(wave_out, agb_lam, agb_flux[:, i],
                                left=0.0, right=0.0)

    return agb_logt, agb_spec


def _load_pagb(wave_out):
    """
    Load post-AGB spectra from Rauch (2003).

    Two metallicity options: halo (index 0) and solar (index 1).
    Stored as L_nu / L_bol — multiply by lbol to get L_nu [L_sun/Hz].

    Returns
    -------
    pagb_logt      : ndarray (14,)      — log10(Teff) grid
    pagb_spec_halo : ndarray (14, N)    — spectra for low-Z (halo)
    pagb_spec_sol  : ndarray (14, N)    — spectra for solar Z
    """
    hot_dir = spectra_dir(HOT_SUBDIR)
    teff_file  = os.path.join(hot_dir, "ipagb.teff")
    solar_file = os.path.join(hot_dir, "ipagb_solar.spec")
    halo_file  = os.path.join(hot_dir, "ipagb_halo.spec")

    teff      = np.loadtxt(teff_file)             # shape (14,) — Teff in K
    pagb_logt = np.log10(teff)

    # spec files: (wavelength, 14 flux columns)
    raw_sol  = np.loadtxt(solar_file)             # shape (9281, 15)
    raw_halo = np.loadtxt(halo_file)

    pagb_lam      = raw_sol[:, 0]
    pagb_flux_sol  = raw_sol[:, 1:]               # shape (9281, 14)
    pagb_flux_halo = raw_halo[:, 1:]

    n_teff = pagb_flux_sol.shape[1]
    pagb_spec_sol  = np.zeros((n_teff, len(wave_out)))
    pagb_spec_halo = np.zeros((n_teff, len(wave_out)))
    for i in range(n_teff):
        pagb_spec_sol[i]  = np.interp(wave_out, pagb_lam, pagb_flux_sol[:, i],
                                      left=0.0, right=0.0)
        pagb_spec_halo[i] = np.interp(wave_out, pagb_lam, pagb_flux_halo[:, i],
                                      left=0.0, right=0.0)

    return pagb_logt, pagb_spec_halo, pagb_spec_sol


def _load_agb_dust(wave_out):
    """
    Load the circumstellar AGB dust (DUSTY) transmission grid, matching FSPS
    sps_setup.f90 (Villaume, Conroy & Johnson 2015).

    Two files ($SPS_HOME/dust/dusty/{Orich,Crich}_dusty.spec), each a grid of
    NTEFF_DAGB × NTAU_DAGB transmission spectra (flux_out/flux_in).  File
    layout: line 1 = nlam; line 2 = wavelength grid; then for each (Teff, tau)
    a line "Teff  log10(tau_1um)" followed by a line of nlam transmission
    values.

    Returns
    -------
    dust_teff : ndarray (2, NTEFF_DAGB)      Teff nodes [K]; index 0=O-rich, 1=C-rich
    dust_logtau : ndarray (2, NTAU_DAGB)     log10(tau_1um) nodes
    dust_trans  : ndarray (2, NTEFF_DAGB, NTAU_DAGB, len(wave_out))
                  transmission resampled onto wave_out (0 below the DUSTY grid,
                  matching FSPS which fills only spec_lambda >= lambda_dagb(1)).
    """
    dust_dir = os.path.join(sps_home(), "dust", "dusty")
    files = {0: "Orich_dusty.spec", 1: "Crich_dusty.spec"}  # 0=O-rich, 1=C-rich

    dust_teff   = np.zeros((2, NTEFF_DAGB))
    dust_logtau = np.zeros((2, NTAU_DAGB))
    dust_trans  = np.zeros((2, NTEFF_DAGB, NTAU_DAGB, len(wave_out)))

    for cstar, fname in files.items():
        with open(os.path.join(dust_dir, fname)) as f:
            nlam = int(f.readline().split()[0])
            lam  = np.array(f.readline().split(), dtype=float)[:nlam]
            for i in range(NTEFF_DAGB):
                for j in range(NTAU_DAGB):
                    teff, logtau = (float(x) for x in f.readline().split()[:2])
                    flux = np.array(f.readline().split(), dtype=float)[:nlam]
                    dust_teff[cstar, i]   = teff
                    dust_logtau[cstar, j] = logtau
                    # resample transmission onto the output grid (0 below grid,
                    # hold last value above, as FSPS's linterparr fill does)
                    dust_trans[cstar, i, j] = np.interp(
                        wave_out, lam, flux, left=0.0, right=flux[-1])
    return dust_teff, dust_logtau, dust_trans


def _compute_tau1(cstar, mact, logt, logl, logg):
    """
    Optical depth at 1 micron for a circumstellar AGB dust shell, replicating
    FSPS's COMPUTE_TAU1 (add_agb_dust.f90; Villaume et al. 2015) with the
    default use_isoc_mdot=0 path (Vassiliadis & Wood 1993 mass loss).

    Parameters (cgs-consistent with sps_vars.f90)
    ----------
    cstar : int    1 if C-rich (C/O>1), else 0
    mact  : float  current mass [M_sun]
    logt  : float  log10(Teff/K)
    logl  : float  log10(L/L_sun)
    logg  : float  log10(g) — the *isochrone* logg (FSPS uses it directly here,
                   not the Stefan-Boltzmann-recomputed value)
    """
    delta_agb = 0.0025 if cstar == 1 else 0.01     # dust-to-gas depends on C/O
    kappa     = 3200.0 if cstar == 1 else 3000.0   # extinction coeff (grain)

    radius = np.sqrt(mact * MSUN * NEWTON / 10**logg) / RSUN   # [R_sun]
    period = 10**(-2.07 + 1.94*np.log10(radius) - 0.9*np.log10(mact))  # [days]
    vexp   = -13.5 + 0.056*period                   # expansion velocity [km/s]
    vexp   = max(min(vexp, 15.0), 3.0)

    # mass-loss rate [M_sun/yr] — Vassiliadis & Wood (1993)
    if period < 500.0:
        if mact < 2.5:
            mdot = 10**(-11.4 + 0.0123*period)
        else:
            mdot = 10**(-11.4 + 0.0125*(period - 100*(mact - 2.5)))
    else:
        mdot = 10**logl / vexp * 1.93e3 * YR2SC / CLIGHT   # superwind

    rin   = (1.92e12 if cstar == 1 else 4.74e12) * (10**logl)**0.5   # [cm]
    delta = delta_agb * vexp**2 / 225. * (10**logl / 1e4)**(-0.6)    # dust/gas
    tau1  = kappa * delta * (mdot*MSUN/YR2SC) / rin / (4*np.pi) / (vexp*1e5)
    return tau1


class SpecLibraries:
    """
    Container for all spectral libraries used in getspec.f90.

    Load once, reuse for every star in the SSP loop.

    Parameters
    ----------
    main_lib : C3KLibrary or MILESLibrary
        The primary stellar spectral library used for Branch 5 (most stars).
        Both libraries share the same BaSeL Teff/logg grid, so the AGB and
        WMBasic libraries are loaded onto whichever wavelength grid main_lib
        provides.

    Attributes
    ----------
    wave                        : wavelength array [Å]
    orich_logz, orich_teff      : O-rich AGB Teff table (metallicity dependence)
    orich_spec                  : O-rich AGB spectra [F_lambda], shape (9, N)
    crich_logt, crich_spec      : C-rich AGB (Aringer), shape (9, N)
    pagb_logt                   : post-AGB Teff grid
    pagb_spec_halo, _sol        : post-AGB spectra, shape (14, N)
    """

    def __init__(self, main_lib):
        self.wave      = main_lib.wave
        self.logt_grid = main_lib.logt_grid   # same BaSeL grid for C3K and MILES
        self.logg_grid = main_lib.logg_grid
        self._main     = main_lib

        print("Loading special spectral libraries (WMBasic, AGB, post-AGB, dust) ...")
        self.wmb_logt, self.wmb_logg, self.wmb_z, self.wmb_spec_allz = \
            _load_wmbasic(self.wave)
        self.orich_logz, self.orich_teff, self.orich_spec = _load_orich_agb(self.wave)
        self.crich_logt, self.crich_spec                  = _load_crich_agb(self.wave)
        self.pagb_logt, self.pagb_spec_halo, self.pagb_spec_sol = _load_pagb(self.wave)
        self.dust_teff, self.dust_logtau, self.dust_trans = _load_agb_dust(self.wave)
        print("  Done.")

    def add_agb_dust(self, spec, agb_dust, mact, logt, logl, logg, ffco):
        """
        Apply a circumstellar AGB dust shell to a star's spectrum, replicating
        FSPS ADD_AGB_DUST (add_agb_dust.f90; Villaume, Conroy & Johnson 2015).

        Called for AGB stars (FSPS applies it to phase 4 and 5).  Computes the
        1-micron optical depth from the stellar parameters, scales it by the
        user ``agb_dust`` factor, looks up the DUSTY transmission by
        (C/O, Teff, log tau_1um) via bilinear interpolation, and multiplies it
        into the spectrum.

        NOTE: FSPS also smooth-degrades the stellar spectrum before applying
        the transmission, but only for lambda in [30000, 1e8] Å (>3 micron);
        that is above the optical/near-IR range, so it is intentionally omitted
        here (it does not affect lambda <= 3 micron).

        Parameters
        ----------
        spec     : ndarray   the star's L_nu spectrum (modified copy returned)
        agb_dust : float      overall tau_1um scale factor (FSPS `agb_dust`)
        mact,logt,logl,logg : float   stellar parameters (logg = isochrone value)
        ffco     : float      C/O flag: >1 -> C-rich, else O-rich

        Returns
        -------
        ndarray : spec * transmission
        """
        cstar = 1 if ffco > 1.0 else 0
        tau1  = _compute_tau1(cstar, mact, logt, logl, logg) * agb_dust
        if tau1 <= TINY:
            return spec

        logtau = np.log10(tau1)
        teff   = 10**logt
        tnodes = self.dust_teff[cstar]      # (NTEFF_DAGB,)
        lnodes = self.dust_logtau[cstar]    # (NTAU_DAGB,)

        jlo = int(np.clip(np.searchsorted(tnodes, teff,   side='right') - 1,
                          0, NTEFF_DAGB - 2))
        klo = int(np.clip(np.searchsorted(lnodes, logtau, side='right') - 1,
                          0, NTAU_DAGB - 2))
        dj = (teff   - tnodes[jlo]) / (tnodes[jlo+1] - tnodes[jlo])
        dk = (logtau - lnodes[klo]) / (lnodes[klo+1] - lnodes[klo])
        # FSPS clamps to [-1, 1] (allows mild extrapolation), not [0, 1]
        dj = min(max(dj, -1.0), 1.0)
        dk = min(max(dk, -1.0), 1.0)

        tr = self.dust_trans[cstar]
        trans = ((1-dj)*(1-dk) * tr[jlo,   klo] +
                    dj *(1-dk) * tr[jlo+1, klo] +
                    dj *   dk  * tr[jlo+1, klo+1] +
                 (1-dj)*   dk  * tr[jlo,   klo+1])
        return spec * trans

    def get_speclib_at_zh(self, zh_mist):
        """Return main speclib interpolated to a MIST [Z/H] (see speclib.py)."""
        from .ssp import interp_speclib_to_zh
        return interp_speclib_to_zh(self._main, zh_mist)

    # Backwards-compatible alias
    def get_c3k_at_zh(self, zh_mist):
        return self.get_speclib_at_zh(zh_mist)

    def wmbasic_at_zh(self, zh_mist):
        """
        Interpolate the WMBasic library to a given MIST [Z/H].

        Uses the same log(Z/Z_sun) convention as the C3K interpolation
        (sps_setup.f90, lines 393-400): WMBasic Z-grid divided by zsol_spec,
        MIST Z divided by zsol → zh_mist directly.

        Returns
        -------
        ndarray, shape (n_wave, 11, 3)
            Spectra in F_nu/L_bol at this metallicity, for each (wave, Teff, logg).
        """
        log_z_iso = zh_mist
        log_z_wmb = np.log10(self.wmb_z / ZSOL_SPEC)

        i1 = int(np.searchsorted(log_z_wmb, log_z_iso, side='right')) - 1
        i1 = np.clip(i1, 0, len(self.wmb_z) - 2)
        i2 = i1 + 1

        dz = (log_z_iso - log_z_wmb[i1]) / (log_z_wmb[i2] - log_z_wmb[i1])
        dz = np.clip(dz, 0.0, 1.0)

        # Interpolate in log flux space (matches sps_setup.f90)
        TINY_WMB = 1e-70
        log_interp = ((1 - dz) * np.log10(self.wmb_spec_allz[i1] + TINY_WMB)
                      +    dz  * np.log10(self.wmb_spec_allz[i2] + TINY_WMB))
        return 10**log_interp   # shape (n_wave, 11, 3)

    def orich_logt_at_zh(self, zh_mist, z_solar=None):
        """
        Return the O-rich AGB log10(Teff) grid at a given isochrone [Z/H].

        The O-rich AGB Teff grid depends on metallicity. This interpolates the
        Orich.teff table (which is in log Z/Z_sol_spec space) to the isochrone
        metallicity — matching the sps_setup.f90 interpolation.

        Parameters
        ----------
        zh_mist : float
            Isochrone [Z/H] on its own solar scale.
        z_solar : float, optional
            Absolute solar Z of the isochrone set, used to turn [Z/H] into an
            absolute Z.  Defaults to MIST (0.0142) so existing MIST calls are
            unchanged; PadovaIsochrones passes 0.019.
        """
        if z_solar is None:
            from .isochrones import Z_SOLAR as MIST_ZSOLAR
            z_solar = MIST_ZSOLAR
        z_iso     = z_solar * 10**zh_mist
        log_z_iso = np.log10(z_iso / ZSOL_SPEC)

        # Interpolate Teff table in logZ space
        i1 = int(np.searchsorted(self.orich_logz, log_z_iso, side='right')) - 1
        i1 = np.clip(i1, 0, len(self.orich_logz) - 2)
        dz = (log_z_iso - self.orich_logz[i1]) / (self.orich_logz[i1+1] - self.orich_logz[i1])
        dz = np.clip(dz, 0.0, 1.0)

        teff_at_zh = (1 - dz) * self.orich_teff[i1, :] + dz * self.orich_teff[i1+1, :]
        return np.log10(teff_at_zh)   # shape (9,)


# -----------------------------------------------------------------------
# Core spectral dispatch — matches FSPS getspec.f90
# -----------------------------------------------------------------------

def get_star_spectrum(mact, logl, logt, phase, ffco,
                      speclib_z, libs, orich_logt_z, wmbasic_z=None, feh=None,
                      spi_agb=False):
    """
    Return the luminosity spectrum of one star in L_sun / Hz.

    Dispatches to the correct spectral library based on phase and Teff,
    matching the if/elif chain in FSPS getspec.f90.

    Parameters
    ----------
    mact    : float — current stellar mass [M_sun]
    logl    : float — log10(L / L_sun)
    logt    : float — log10(Teff / K)
    phase   : float — MIST evolutionary phase code (0=MS, 2=RGB, ... 6=postAGB)
    ffco    : float — C/O composition flag: <= 1.0 → O-rich, > 1.0 → C-rich
    speclib_z : ndarray (NLOGG, NLOGT, NSPEC)
        C3K library pre-interpolated to this metallicity (from ssp.py).
    libs    : SpecLibraries
        All loaded spectral libraries.
    orich_logt_z : ndarray (9,)
        O-rich AGB log10(Teff) grid interpolated to this metallicity.
    feh : float, optional
        [Fe/H] of the isochrone.  When provided and libs._main has
        lbol_normalized=True (SPILibrary), Branch 5 calls the SPI polynomial
        directly at the star's exact (Teff, logg) instead of bilinearly
        interpolating from the pre-tabulated BaSeL grid.

    Returns
    -------
    spec : ndarray (NSPEC,) — L_nu in L_sun / Hz
    """
    lbol = 10**logl

    # ------------------------------------------------------------------
    # Branch 1: Hot post-AGB (Rauch 2003 non-LTE)
    #   phase == 6  AND  log Teff >= 4.699  (i.e. Teff >= 50,000 K)
    # ------------------------------------------------------------------
    if phase == 6.0 and logt >= LOGT_PAGB_MIN:
        pagb_logt = libs.pagb_logt

        jlo = int(np.searchsorted(pagb_logt, logt, side='right')) - 1
        jlo = np.clip(jlo, 0, len(pagb_logt) - 2)
        t   = (logt - pagb_logt[jlo]) / (pagb_logt[jlo+1] - pagb_logt[jlo])
        t   = np.clip(t, 0.0, 1.0)

        # Choose solar or halo spectrum based on metallicity
        # FSPS uses solar if Z/Zsol > 0.5  (i.e. [Z/H] > -0.3)
        from .isochrones import Z_SOLAR as MIST_ZSOLAR
        # We don't have zh here, but we can infer it from loggi... instead
        # pass via speclib_z (we'll use a simpler approach — caller sets this)
        # For now, always use solar (caller can override if needed)
        pagb_spec = libs.pagb_spec_sol

        # Spectra are L_nu / L_bol — scale by lbol
        ispec = (1 - t) * pagb_spec[jlo] + t * pagb_spec[jlo + 1]
        return lbol * ispec

    # ------------------------------------------------------------------
    # Branch 2: O-rich TP-AGB (Lançon & Mouhcine 2002)
    #   phase == 5  AND  log Teff < 3.6  AND  C/O <= 1
    # ------------------------------------------------------------------
    elif phase == 5.0 and logt < LOGT_AGB_MAX and ffco <= 1.0 and not spi_agb:
        jlo = int(np.searchsorted(orich_logt_z, logt, side='right')) - 1
        jlo = np.clip(jlo, 0, len(orich_logt_z) - 2)
        t   = (logt - orich_logt_z[jlo]) / (orich_logt_z[jlo+1] - orich_logt_z[jlo])
        t   = np.clip(t, 0.0, 1.0)

        # Spectra are F_lambda — convert to F_nu:  F_nu = F_lam * lam² / c
        ispec_flam = (1 - t) * libs.orich_spec[jlo] + t * libs.orich_spec[jlo + 1]
        ispec = ispec_flam * libs.wave**2 / CLIGHT

        # Scale by lbol (spectra are surface flux normalized to unit lbol)
        return lbol * ispec

    # ------------------------------------------------------------------
    # Branch 3: C-rich TP-AGB (Aringer et al. 2009)
    #   phase == 5  AND  log Teff < 3.6  AND  C/O > 1
    # ------------------------------------------------------------------
    elif phase == 5.0 and logt < LOGT_AGB_MAX and ffco > 1.0 and not spi_agb:
        crich_logt = libs.crich_logt

        jlo = int(np.searchsorted(crich_logt, logt, side='right')) - 1
        jlo = np.clip(jlo, 0, len(crich_logt) - 2)
        t   = (logt - crich_logt[jlo]) / (crich_logt[jlo+1] - crich_logt[jlo])
        t   = np.clip(t, 0.0, 1.0)

        # Spectra are F_nu / L_bol — scale by lbol
        ispec = (1 - t) * libs.crich_spec[jlo] + t * libs.crich_spec[jlo + 1]
        return lbol * ispec

    # ------------------------------------------------------------------
    # Branch 4: WMBasic hot MS stars (Eldridge via FSPS)
    #   phase == 0  AND  log Teff > wmb_logt[0]  (~25,000 K)
    #   Spectra are F_nu / L_bol — scale by lbol (no R² needed)
    #   logt_cut = MAX(wmb_logt[0], logt_wmb_hot); logt_wmb_hot=0 by default
    # ------------------------------------------------------------------
    elif (phase == 0.0 and wmbasic_z is not None
          and logt > libs.wmb_logt[0]):

        wmb_logt = libs.wmb_logt
        wmb_logg = libs.wmb_logg

        # Recompute logg (same as FSPS — not from isochrone column)
        loggi = np.log10(GSIG4PI * mact / lbol) + 4.0 * logt

        jlo = int(np.searchsorted(wmb_logt, logt, side='right')) - 1
        jlo = np.clip(jlo, 0, len(wmb_logt) - 2)
        klo = int(np.searchsorted(wmb_logg, loggi, side='right')) - 1
        klo = np.clip(klo, 0, len(wmb_logg) - 2)

        t = (logt  - wmb_logt[jlo]) / (wmb_logt[jlo+1] - wmb_logt[jlo])
        u = (loggi - wmb_logg[klo]) / (wmb_logg[klo+1] - wmb_logg[klo])
        t = np.clip(t, 0.0, 1.0)
        u = np.clip(u, 0.0, 1.0)

        # wmbasic_z has shape (n_wave, n_logt, n_logg)
        ispec = ((1-t)*(1-u) * wmbasic_z[:, jlo,   klo  ] +
                    t *(1-u) * wmbasic_z[:, jlo+1, klo  ] +
                    t *   u  * wmbasic_z[:, jlo+1, klo+1] +
                 (1-t)*   u  * wmbasic_z[:, jlo,   klo+1])
        return lbol * ispec

    # ------------------------------------------------------------------
    # Branch 5: main library — all other stars
    #   Bilinear interpolation in (log Teff, log g), then scale to L_nu.
    #
    #   Two scaling conventions depending on the library:
    #     C3K / MILES (lbol_normalized=False):
    #       ispec = F_ν_surface  →  L_ν = (4π)² R² / L_sun × ispec
    #     SPI / VCJ  (lbol_normalized=True):
    #       ispec = F_ν / L_bol  →  L_ν = L_bol × ispec  (= 10^logl × ispec)
    # ------------------------------------------------------------------
    else:
        # Recompute logg from Stefan-Boltzmann (same as FSPS — not using isoc logg)
        loggi = np.log10(GSIG4PI * mact / lbol) + 4.0 * logt

        logt_grid = libs.logt_grid
        logg_grid = libs.logg_grid

        jlo = int(np.searchsorted(logt_grid, logt, side='right')) - 1
        jlo = np.clip(jlo, 0, len(logt_grid) - 2)
        klo = int(np.searchsorted(logg_grid, loggi, side='right')) - 1
        klo = np.clip(klo, 0, len(logg_grid) - 2)

        t = (logt  - logt_grid[jlo]) / (logt_grid[jlo+1] - logt_grid[jlo])
        u = (loggi - logg_grid[klo]) / (logg_grid[klo+1] - logg_grid[klo])
        t = np.clip(t, 0.0, 1.0)
        u = np.clip(u, 0.0, 1.0)

        # Check for missing grid points (zero flux = off-grid sentinel)
        corners = [speclib_z[klo,   jlo,   :],
                   speclib_z[klo,   jlo+1, :],
                   speclib_z[klo+1, jlo,   :],
                   speclib_z[klo+1, jlo+1, :]]

        if getattr(libs._main, 'partial_coverage', False):
            # Per-wavelength validity blend (for hybrid grids like MILES_XSL
            # whose hot/low-g corner is populated only in the UV and zeroed
            # redward).  At each wavelength, blend ONLY the corners that are
            # nonzero there, renormalizing the bilinear weights over the valid
            # subset — so a corner that is zero over some range contributes
            # only where it has real flux and is never blended in as valid zero.
            # Where all four corners share full coverage this is bit-identical
            # to plain bilinear (weights sum to 1); where all four are zero the
            # output stays zero.  Gated by the library flag so C3K/MILES/SPI
            # keep FSPS's naive zero-blend (byte-identity preserved).
            C = np.stack(corners, axis=0)                        # (4, nspec)
            W = np.array([(1-t)*(1-u), t*(1-u), (1-t)*u, t*u])   # (4,)
            valid = C > TINY
            wsum  = (W[:, None] * valid).sum(axis=0)             # (nspec,)
            num   = (W[:, None] * np.where(valid, C, 0.0)).sum(axis=0)
            good  = wsum > TINY
            ispec = np.where(good, num / np.where(good, wsum, 1.0), 0.0)
        else:
            all_zero = [np.all(c < TINY) for c in corners]
            if all(all_zero):
                return np.zeros(speclib_z.shape[2])
            elif any(all_zero):
                # Crude fallback: use nearest valid corner (matches FSPS)
                ispec = next(c for c, z in zip(corners, all_zero) if not z)
            else:
                # Normal bilinear interpolation
                ispec = ((1-t)*(1-u) * corners[0] +
                            t *(1-u) * corners[1] +
                         (1-t)*   u  * corners[2] +
                            t *   u  * corners[3])

        # Scale to luminosity
        if getattr(libs._main, 'lbol_normalized', False):
            if feh is not None:
                # Direct SPI evaluation at the star's exact (Teff, logg, feh) —
                # avoids bilinear interpolation error on the coarse BaSeL grid.
                teff  = 10**logt
                _spec = libs._main._spi_spectrum_fnu(teff, loggi, feh)
                if _spec is None:
                    # Fallback: C3K converted to Lbol-normalized units
                    Z = libs._main.z_grid[
                        np.argmin(np.abs(libs._main.zh_grid - feh))]
                    _spec = libs._main._c3k_to_lbol(teff, loggi, Z)
                return lbol * _spec
            else:
                # Lbol-normalized grid path (used when feh not passed)
                return lbol * ispec
        else:
            # C3K/MILES: ispec = F_ν_surface  →  L_ν = (4π)² R² / L_sun × ispec
            r2 = mact * MSUN * NEWTON / (10**loggi)
            return (4.0 * np.pi)**2 * r2 / LSUN * ispec
