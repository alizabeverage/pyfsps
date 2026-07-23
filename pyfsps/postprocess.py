"""
postprocess.py
--------------
Optional, OFF-BY-DEFAULT downstream operations applied to an already-built
SSP or CSP spectrum.  Each function replicates the corresponding FSPS routine
exactly (file references below).  The validated SSP core (ssp.build_ssp /
build_ssp_grid) is never touched — if you apply none of these, the output is
byte-identical to the validated state.

Contents
  smooth_velocity   -> FSPS smoothspec.f90 (smooth_velocity=1, smoothspec_fast=1)
  library_sigma_kms -> intrinsic library resolution (from the .res files)
  attenuation_curve -> FSPS attn_curve.f90 (dust_type 0,1,2)
  apply_dust /
  apply_dust_ssp    -> FSPS add_dust.f90 (attenuation only; Charlot & Fall split)
  apply_igm         -> FSPS igm_absorb.f90 (Madau 1995)
  to_observed_frame -> observed-frame wavelength + cosmological dimming
"""

import os
import numpy as np

from .paths import spectra_dir

CLIGHT_AA = 2.9979e18            # Å/s   (FSPS `clight`)
CKMS      = CLIGHT_AA / 1e13     # km/s  (FSPS `ckms = clight/1E13` = 2.9979e5)


# =====================================================================
# 1a. Velocity broadening  (FSPS smoothspec.f90)
# =====================================================================

def smooth_velocity(wave, spec, sigma_kms, min_wave=1e3, max_wave=1e4, m=4):
    """
    Gaussian velocity broadening, an exact replica of FSPS SMOOTHSPEC with
    ``smooth_velocity=1`` and ``smoothspec_fast=1`` (the FSPS defaults).

    For each output pixel i within [min_wave, max_wave], FSPS integrates the
    input over a +/- m*sigma velocity window with a Gaussian-in-velocity
    kernel, using trapezoidal quadrature normalized to unit area.  Pixels
    outside [min_wave, max_wave] are passed through unchanged.

    ==================================================================
    TWO PATHS — READ THIS BEFORE FITTING A REAL GALAXY.
    ==================================================================
    This function convolves *BY* ``sigma_kms``.  It does NOT subtract the
    library's intrinsic resolution.  There are two correct ways to use it:

      (A) FSPS-matching path (reproduce ``sigma_smooth`` exactly):
              smooth_velocity(wave, spec, sigma_kms=sigma)
          Result = library resolution AND sigma added in quadrature.  Use
          this only to compare against FSPS.

      (B) Physical path (broaden a model TO a galaxy's dispersion):
              sig_lib = library_sigma_kms("miles", wave)     # ~64 km/s
              sig     = np.sqrt(target**2 - sig_lib**2)
              smooth_velocity(wave, spec, sigma_kms=sig)
          Subtract the library resolution in quadrature FIRST, else you
          overshoot.

    Concretely: a MILES SSP already has sigma ~ 64 km/s (2.5 A FWHM).
    Broadening it directly to a target of, say, 200 km/s via path (A)
    yields sqrt(64^2 + 200^2) ~ 210 km/s — it OVER-SMOOTHS by ~64 km/s.
    For real-galaxy fitting use path (B).  (C3K is higher resolution, so the
    error is smaller but still non-zero; use ``library_sigma_kms("c3k", ...)``.)
    ==================================================================

    Parameters
    ----------
    wave : ndarray (n,)     wavelength [Å], ascending
    spec : ndarray (n,)     spectrum (any Lnu units)
    sigma_kms : float       velocity dispersion of the kernel [km/s]
    min_wave, max_wave : float   only this range is smoothed (FSPS defaults 1e3, 1e4)
    m : int                 kernel truncation at +/- m*sigma (FSPS m=4)
    """
    wave = np.asarray(wave, float)
    spec = np.asarray(spec, float)
    if sigma_kms <= 0:
        return spec.copy()

    out = spec.copy()
    n = len(wave)
    inband = np.where((wave >= min_wave) & (wave <= max_wave))[0]
    for i in inband:
        xmax = wave[i] * (m * sigma_kms / CKMS + 1.0)
        ih = min(int(np.searchsorted(wave, xmax, side="right")) - 1, n - 1)
        il = max(2 * i - ih, 0)
        if il == ih:
            continue
        sl = slice(il, ih + 1)
        vel  = (wave[i] / wave[sl] - 1.0) * CKMS
        func = np.exp(-vel**2 / (2.0 * sigma_kms**2)) / (np.sqrt(2 * np.pi) * sigma_kms)
        norm = np.trapezoid(func, vel)
        out[i] = np.trapezoid(func * spec[sl], vel) / norm
    return out


def library_sigma_kms(library, wave=None):
    """
    Intrinsic spectral resolution of a library, as sigma_v [km/s] per
    wavelength, read from the FSPS ``.res`` file (which stores exactly this;
    e.g. MILES ~64 km/s in the optical = 2.5 Å FWHM at 5000 Å).  Negative
    entries in the file flag wavelengths outside the finite-resolution range
    (theoretical continuation); these are returned as NaN.

    library : "miles" or "c3k"
    wave    : optional target grid to interpolate onto; else native grid.
    """
    fmap = {"miles": ("MILES", "miles.res", "miles.lambda"),
            "c3k":   ("C3K", "c3k_afe+0.0.res", "c3k_afe+0.0.lambda")}
    sub, resf, lamf = fmap[library.lower()]
    d   = spectra_dir(sub)
    res = np.loadtxt(os.path.join(d, resf))
    lam = np.loadtxt(os.path.join(d, lamf))
    res = np.where(res > 0, res, np.nan)          # neg = out of resolved range
    if wave is None:
        return lam, res
    return np.interp(wave, lam, res)


# =====================================================================
# 1b. Dust attenuation  (FSPS attn_curve.f90 + add_dust.f90, attenuation only)
# =====================================================================

def attenuation_curve(wave, dust_type=0, dust_index=-0.7, mwr=3.1, uvb=1.0):
    """
    Diffuse-dust attenuation curve tau(lambda)/tau_V, replicating FSPS
    attn_curve.f90.  Normalized so the V-band (5500 Å) optical depth = 1
    (multiply by dust2 to scale).  Implemented dust_type values:

      0 : power law,  (lambda/5500)^dust_index
      1 : Cardelli/Clayton/Mathis (1989) MW curve with R_V=mwr, UV-bump=uvb
      2 : Calzetti et al. (2000) starburst curve (R_V=4.05)
    """
    wave = np.asarray(wave, float)
    lamv = 5500.0

    if dust_type == 0:
        return (wave / lamv) ** dust_index

    if dust_type == 2:
        dd63 = 6300.0
        x = 1e4 / wave
        cal = np.where(
            wave >= dd63,
            1.17 * (-1.857 + 1.04 * x) + 1.78,
            1.17 * (-2.156 + 1.509 * x - 0.198 * x**2 + 0.011 * x**3) + 1.78,
        )
        cal = cal / 0.44 / 4.05                    # R = 4.05
        cal = np.clip(cal, 0.0, None)              # FSPS zeroes negatives redward
        return cal

    if dust_type == 1:
        # CCM89, piecewise in x = 1/lambda[micron]; a,b combine as a + b/R_V
        x = 1e4 / wave
        y = x - 1.82
        a = np.zeros_like(x); b = np.zeros_like(x)
        # IR: 0.3 <= x < 1.1
        ir = (x >= 0.3) & (x < 1.1)
        a[ir] =  0.574 * x[ir]**1.61
        b[ir] = -0.527 * x[ir]**1.61
        # optical/NIR: 1.1 <= x < 3.3
        op = (x >= 1.1) & (x < 3.3); yy = y[op]
        a[op] = (1 + 0.17699*yy - 0.50447*yy**2 - 0.02427*yy**3 + 0.72085*yy**4
                 + 0.01979*yy**5 - 0.77530*yy**6 + 0.32999*yy**7)
        b[op] = (1.41338*yy + 2.28305*yy**2 + 1.07233*yy**3 - 5.38434*yy**4
                 - 0.62251*yy**5 + 5.30260*yy**6 - 2.09002*yy**7)
        # NUV: 3.3 <= x < 5.9
        nuv = (x >= 3.3) & (x < 5.9); xx = x[nuv]
        a[nuv] = 1.752 - 0.316*xx - 0.104/((xx-4.67)**2 + 0.341)*uvb
        b[nuv] = -3.09 + 1.825*xx + 1.206/((xx-4.62)**2 + 0.263)*uvb
        # MUV: 5.9 <= x < 8.0
        muv = (x >= 5.9) & (x < 8.0); xx = x[muv]
        fa = -0.04473*(xx-5.9)**2 - 0.009779*(xx-5.9)**3
        fb =  0.2130*(xx-5.9)**2 + 0.1207*(xx-5.9)**3
        a[muv] = 1.752 - 0.316*xx - 0.104/((xx-4.67)**2 + 0.341)*uvb + fa
        b[muv] = -3.09 + 1.825*xx + 1.206/((xx-4.62)**2 + 0.263)*uvb + fb
        # FUV: x >= 8.0
        fuv = x >= 8.0; xx = x[fuv]
        a[fuv] = -1.073 - 0.628*(xx-8.) + 0.137*(xx-8.)**2 - 0.070*(xx-8.)**3
        b[fuv] = 13.67 + 4.257*(xx-8.) - 0.42*(xx-8.)**2 + 0.374*(xx-8.)**3
        return a + b / mwr

    raise ValueError(f"dust_type={dust_type} not implemented "
                     "(supported: 0 power-law, 1 CCM89 MW, 2 Calzetti)")


def apply_dust(wave, spec_young, spec_old, dust1=0.0, dust2=0.0,
               dust_type=0, dust_index=-0.7, dust1_index=-1.0,
               dust3=0.0, frac_obrun=0.0, frac_nodust=0.0, mwr=3.1, uvb=1.0):
    """
    Charlot & Fall two-component attenuation, replicating FSPS add_dust.f90
    (attenuation part only; dust *emission* is intentionally not applied here).

      young stars : birth-cloud power law exp(-dust1 (lambda/5500)^dust1_index)
                    plus diffuse; a frac_obrun escapes dust-free
      old stars   : diffuse only (optionally +dust3 extra)
      diffuse     : exp(-dust2 * attenuation_curve(dust_type))
      frac_nodust : fraction of the diffuse screen that is dust-free

    Pass the young/old *spectra* already split by age (see apply_dust_ssp for
    a single SSP; a CSP splits its SSP grid at dust_tesc).
    """
    wave = np.asarray(wave, float)
    spec_young = np.asarray(spec_young, float)
    spec_old   = np.asarray(spec_old, float)
    tau_diff = attenuation_curve(wave, dust_type, dust_index, mwr, uvb)

    cspi = (spec_young * np.exp(-dust1 * (wave / 5500.0) ** dust1_index) * (1 - frac_obrun)
            + spec_young * frac_obrun
            + spec_old * np.exp(-dust3 * tau_diff))
    diff_dust = np.exp(-dust2 * tau_diff)
    return (1 - frac_nodust) * cspi * diff_dust + cspi * frac_nodust


def apply_dust_ssp(wave, spec, log_age_yr, dust_tesc=7.0, **kw):
    """
    Apply two-component dust to a single SSP.  FSPS splits stars younger/older
    than 10**dust_tesc yr; an SSP is entirely one or the other.
    """
    spec = np.asarray(spec, float)
    z = np.zeros_like(spec)
    if log_age_yr < dust_tesc:
        return apply_dust(wave, spec, z, **kw)   # young -> birth cloud + diffuse
    return apply_dust(wave, z, spec, **kw)        # old   -> diffuse only


# =====================================================================
# 1c. IGM absorption (FSPS igm_absorb.f90) + observed frame
# =====================================================================

_LYW = np.array([1215.67, 1025.72, 972.537, 949.743, 937.803, 930.748,
                 926.226, 923.150, 920.963, 919.352, 918.129, 917.181,
                 916.429, 915.824, 915.329, 914.919, 914.576])
_LYCOEFF = np.array([0.0036, 0.0017, 0.0011846, 0.0009410, 0.0007960,
                     0.0006967, 0.0006236, 0.0005665, 0.0005200, 0.0004817,
                     0.0004487, 0.0004200, 0.0003947, 0.000372, 0.000352,
                     0.0003334, 0.00031644])
_LYLIM = 911.75
_A_METAL = 0.0017


def apply_igm(wave, spec, zred, igm_factor=1.0):
    """
    Madau (1995) IGM absorption, an exact replica of FSPS igm_absorb.f90.
    ``wave`` is the rest-frame wavelength; the optical depth is evaluated at
    the observed wavelength lambda*(1+z) and applied to the rest-frame
    spectrum.  ``igm_factor`` scales the optical depth (FSPS igm_factor).
    """
    wave = np.asarray(wave, float)
    spec = np.asarray(spec, float)
    z1   = 1.0 + zred
    lobs = wave * z1
    xc   = lobs / _LYLIM
    tau  = np.zeros_like(wave)

    # Lyman-series line blanketing
    for i, (lw, coeff) in enumerate(zip(_LYW, _LYCOEFF)):
        vv = int(np.clip(np.searchsorted(wave, lw, side="right") - 1, 0, len(wave) - 1))
        tau[:vv + 1] += coeff * (lobs[:vv + 1] / lw) ** 3.46
        if i == 0:
            tau[:vv + 1] += _A_METAL * (lobs[:vv + 1] / lw) ** 1.68

    # Lyman-continuum absorption (Madau 1995 Eq. 16 approximation)
    if wave[0] < _LYLIM:
        vv = int(np.clip(np.searchsorted(wave, _LYLIM, side="right") - 1, 0, len(wave) - 1))
        s = slice(0, vv + 1)
        tau[s] += (0.25 * xc[s]**3 * (z1**0.46 - xc[s]**0.46)
                   + 9.4 * xc[s]**1.5 * (z1**0.18 - xc[s]**0.18)
                   - 0.7 * xc[s]**3 * (xc[s]**(-1.32) - z1**(-1.32))
                   - 0.023 * (z1**1.68 - xc[s]**1.68))

    # cap tau at its max blueward (FSPS: LyC fit breaks down at short lambda)
    vv = int(np.argmax(tau))
    tau[:vv + 1] = tau[vv]

    return spec * np.exp(-tau * igm_factor)


def to_observed_frame(wave, spec_lnu, zred, cosmology=None):
    """
    Convert a rest-frame luminosity spectrum L_nu [Lsun/Hz] to an observed-frame
    flux density.

    FSPS convention: ``get_spectrum`` returns the *rest-frame* L_nu; ``zred``
    does not alter that spectrum, it is used downstream to place the SED in the
    observed frame for photometry.  This helper does that placement explicitly:

        lambda_obs = lambda_rest * (1 + z)
        f_nu(obs)  = (1 + z) * L_nu(rest) / (4 pi d_L(z)^2)

    Cosmology (stated): astropy FlatLambdaCDM(H0=70, Om0=0.3) unless another
    astropy cosmology object is passed.  Returns (wave_obs [Å],
    f_nu [Lsun/Hz/cm^2]); multiply by 3.839e33 for erg/s/Hz/cm^2.
    """
    wave = np.asarray(wave, float)
    spec_lnu = np.asarray(spec_lnu, float)
    if zred <= 0:
        return wave.copy(), spec_lnu.copy()
    if cosmology is None:
        from astropy.cosmology import FlatLambdaCDM
        cosmology = FlatLambdaCDM(H0=70, Om0=0.3)
    import astropy.units as u
    dl_cm = cosmology.luminosity_distance(zred).to(u.cm).value
    wave_obs = wave * (1.0 + zred)
    f_nu = (1.0 + zred) * spec_lnu / (4.0 * np.pi * dl_cm**2)
    return wave_obs, f_nu
