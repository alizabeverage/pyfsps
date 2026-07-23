"""
imf.py
------
Initial Mass Functions (IMFs) for stellar population synthesis.

The IMF, written xi(m) or dN/dm, gives the number of stars formed per unit
initial mass interval.

This module provides two layers:

  Raw functions (_salpeter_raw, _kroupa_raw, _chabrier_raw):
    Return the un-normalized IMF shape at any array of masses.  These are
    safe to call with a single mass value (e.g. inside scipy.integrate.quad)
    and match the functional forms in FSPS's imf.f90.

  Normalized functions (salpeter, kroupa, chabrier):
    Divide by the trapezoidal integral over [M_LOW, M_HIGH] so the function
    integrates to 1 over that range.  Convenient for plotting.

The three IMFs are:
  Salpeter (1955)  — a single power law; simple but overproduces low-mass stars
  Kroupa (2001)    — broken power law; better match to observations
  Chabrier (2003)  — log-normal below 1 Msun, power law above; similar to Kroupa

FSPS parameter values used here (from sps_vars.f90):
  Kroupa:   slopes [1.3, 2.3, 2.3] with breaks at 0.5 and 1.0 Msun
  Chabrier: mc=0.08, sigma^2=0.69^2, high-mass slope=-1.3 (then /mass for dN/dM)
  Salpeter: slope=2.35
"""

import numpy as np


# Standard stellar mass limits used throughout this code (matches FSPS)
M_LOW  = 0.08   # hydrogen burning limit (solar masses)
M_HIGH = 120.0  # upper stellar mass limit (solar masses)


# -----------------------------------------------------------------------
# Raw (unnormalized) IMF shapes — safe to call with a single mass value
# -----------------------------------------------------------------------

def _salpeter_raw(masses):
    """Salpeter (1955): single power law xi(m) ∝ m^(-2.35)."""
    masses = np.atleast_1d(np.asarray(masses, dtype=float))
    return masses ** (-2.35)


def _kroupa_raw(masses):
    """
    Kroupa (2001) as implemented in FSPS imf.f90.

    Three segments with continuity enforced at each break:
      0.08 <= m < 0.50 : m^(-1.3)
      0.50 <= m < 1.00 : 0.5^(2.3-1.3) * m^(-2.3)
      1.00 <= m        : 0.5^(2.3-1.3) * m^(-2.3)   (same as above with defaults)

    With the default slopes [1.3, 2.3, 2.3] the 0.5–1.0 and ≥1.0 segments are
    identical, so the IMF effectively has one break at 0.5 Msun.
    """
    masses = np.atleast_1d(np.asarray(masses, dtype=float))
    xi = np.zeros_like(masses)

    low  = (masses >= 0.08) & (masses < 0.50)
    mid  = (masses >= 0.50) & (masses < 1.00)
    high = masses >= 1.00

    # Continuity factor at 0.5 Msun: k = 0.5^(-alpha1 + alpha2) = 0.5^1
    k = 0.5 ** (-1.3 + 2.3)

    xi[low]  = masses[low] ** (-1.3)
    xi[mid]  = k * masses[mid]  ** (-2.3)
    xi[high] = k * masses[high] ** (-2.3)

    return xi


def _chabrier_raw(masses):
    """
    Chabrier (2003) as implemented in FSPS imf.f90.

    Below 1 Msun: log-normal in log10(m) then divided by m to give dN/dM.
    Above 1 Msun: power law with continuity at 1 Msun.

    FSPS parameters (sps_vars.f90): mc=0.08, sigma^2=0.69^2, high slope=1.3.
    """
    masses = np.atleast_1d(np.asarray(masses, dtype=float))
    xi = np.zeros_like(masses)

    mc     = 0.08
    sigma2 = 0.69 ** 2
    ind    = 1.3       # high-mass power law index (positive)

    low  = masses < 1.0
    high = masses >= 1.0

    # Log-normal in log space, divided by m to convert dN/d(lnM) → dN/dM
    xi[low] = (
        np.exp(-((np.log10(masses[low]) - np.log10(mc))**2) / (2.0 * sigma2))
        / masses[low]
    )

    # Continuity factor at 1 Msun
    lognorm_at_1 = np.exp(-(np.log10(mc))**2 / (2.0 * sigma2)) / 1.0
    powerlaw_at_1 = 1.0 ** (-ind)
    k = lognorm_at_1 / powerlaw_at_1

    xi[high] = k * masses[high] ** (-ind)

    return xi


# Map IMF name → raw function (for use inside numerical integrators)
RAW_IMF_FUNCTIONS = {
    "salpeter": _salpeter_raw,
    "kroupa":   _kroupa_raw,
    "chabrier": _chabrier_raw,
}


# -----------------------------------------------------------------------
# Normalized IMF functions — integrate to 1 over [M_LOW, M_HIGH]
# These are convenient for plotting and quick calculations.
# -----------------------------------------------------------------------

def _normalize_on_grid(xi, masses):
    """Trapezoidal integral of xi over the provided mass array."""
    return np.trapezoid(xi, masses)


def salpeter(masses):
    """
    Salpeter (1955) IMF normalized to integrate to 1 over [M_LOW, M_HIGH].

    Parameters
    ----------
    masses : array-like, shape (N,) — must have N >= 2 for normalization.

    Returns
    -------
    xi : ndarray — normalized dN/dm at each mass.
    """
    masses = np.atleast_1d(np.asarray(masses, dtype=float))
    xi = _salpeter_raw(masses)
    return xi / _normalize_on_grid(xi, masses)


def kroupa(masses):
    """
    Kroupa (2001) IMF normalized to integrate to 1 over [M_LOW, M_HIGH].

    Parameters
    ----------
    masses : array-like, shape (N,) — must have N >= 2 for normalization.

    Returns
    -------
    xi : ndarray — normalized dN/dm at each mass.
    """
    masses = np.atleast_1d(np.asarray(masses, dtype=float))
    xi = _kroupa_raw(masses)
    return xi / _normalize_on_grid(xi, masses)


def chabrier(masses):
    """
    Chabrier (2003) IMF normalized to integrate to 1 over [M_LOW, M_HIGH].

    Parameters
    ----------
    masses : array-like, shape (N,) — must have N >= 2 for normalization.

    Returns
    -------
    xi : ndarray — normalized dN/dm at each mass.
    """
    masses = np.atleast_1d(np.asarray(masses, dtype=float))
    xi = _chabrier_raw(masses)
    return xi / _normalize_on_grid(xi, masses)


# Convenience dict of normalized functions (for plotting / user-facing use)
IMF_FUNCTIONS = {
    "salpeter": salpeter,
    "kroupa":   kroupa,
    "chabrier": chabrier,
}


if __name__ == "__main__":
    """
    Demo: plot all three IMFs on the same axes.
    Run with: uv run python imf.py
    """
    import matplotlib.pyplot as plt

    masses = np.logspace(np.log10(M_LOW), np.log10(M_HIGH), 500)

    fig, ax = plt.subplots(figsize=(7, 5))

    for name, func in IMF_FUNCTIONS.items():
        xi = func(masses)
        ax.plot(masses, xi * masses, label=name.capitalize())

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Initial mass (M$_\odot$)")
    ax.set_ylabel(r"$m \cdot \xi(m)$  (mass-weighted IMF)")
    ax.set_title("IMF comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig("imf_comparison.png", dpi=150)
    print("Plot saved to imf_comparison.png")

    print("\nFraction of total stellar mass in each range (Kroupa IMF):")
    xi = kroupa(masses)
    total = np.trapezoid(xi * masses, masses)
    ranges = [(0.08, 0.5, "low-mass  (0.08-0.5 Msun)"),
              (0.5,  2.0, "solar     (0.5-2.0 Msun)"),
              (2.0, 120., "high-mass (2-120 Msun)")]
    for m_lo, m_hi, label in ranges:
        mask = (masses >= m_lo) & (masses <= m_hi)
        frac = np.trapezoid((xi * masses)[mask], masses[mask]) / total
        print(f"  {label}: {frac:.1%}")
