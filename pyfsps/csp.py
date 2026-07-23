"""
csp.py
------
Build a Composite Stellar Population (CSP) by convolving an SSP age grid
with a star formation history (SFH).

The basic idea:
  A galaxy observed at age t_obs formed stars continuously from t=0 to t=t_obs.
  Stars formed at time t' now have age τ = t_obs − t'.  The CSP spectrum is:

      F_CSP(λ) = ∫₀^t_obs  SFR(t') × F_SSP(λ, t_obs − t')  dt'

  We evaluate this integral numerically using the discrete SSP age grid as
  quadrature points, with trapezoidal weights in linear time.

  The output is normalized so that the total stellar mass ever formed = 1 M☉,
  matching the SSP convention (L_sun / Hz / M_sun formed).

SFH options
-----------
  'tau'      exponentially declining:  SFR ∝ exp(−t / tau)
  'delayed'  delayed exponential:      SFR ∝ (t / tau) × exp(−t / tau)
  'const'    constant:                 SFR = 1
  'linear'   linearly rising:          SFR ∝ t
  'lognorm'  log-normal in time:       SFR ∝ exp(−(ln t − ln t_peak)² / 2σ²)

Usage
-----
  import h5py, numpy as np
  from csp import build_csp

  with h5py.File('ssp_grid_zh+0.00.h5', 'r') as f:
      wave     = f['wave'][:]
      specs    = f['specs'][:]
      log_ages = f['log_ages'][:]
      mass     = f['mass_living'][:]
      lbol     = f['lbol'][:]

  spec, m, lb, sfr = build_csp(wave, specs, log_ages, mass, lbol,
                                sfh='tau', tau=1.0, t_obs=10.0)
"""

import numpy as np


# -----------------------------------------------------------------------
# SFH shapes — t is time since first star formation [Gyr], t >= 0
# All functions return an array; normalization is handled by build_csp.
# -----------------------------------------------------------------------

def _sfh_tau(t, tau, **kw):
    """Exponentially declining: SFR ∝ exp(−t / tau)"""
    return np.exp(-np.asarray(t) / tau)


def _sfh_delayed(t, tau, **kw):
    """Delayed exponential: SFR ∝ (t/tau) × exp(−t/tau). Peaks at t = tau."""
    t = np.asarray(t)
    return (t / tau) * np.exp(-t / tau)


def _sfh_const(t, **kw):
    """Constant SFR."""
    return np.ones_like(np.asarray(t, dtype=float))


def _sfh_linear(t, **kw):
    """Linearly rising SFR ∝ t."""
    return np.asarray(t, dtype=float)


def _sfh_lognorm(t, tau, t_peak=2.0, **kw):
    """
    Log-normal SFR peaked at t_peak [Gyr], width sigma = tau.
    SFR ∝ exp(−(ln t − ln t_peak)² / (2 tau²))
    """
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    pos = t > 0
    out[pos] = np.exp(-(np.log(t[pos]) - np.log(t_peak))**2 / (2 * tau**2))
    return out


SFH_FUNCTIONS = {
    'tau':     _sfh_tau,
    'delayed': _sfh_delayed,
    'const':   _sfh_const,
    'linear':  _sfh_linear,
    'lognorm': _sfh_lognorm,
}


# -----------------------------------------------------------------------
# Main CSP builder
# -----------------------------------------------------------------------

def build_csp(wave, ssp_specs, log_ages, ssp_mass, ssp_lbol,
              sfh='tau', tau=1.0, t_obs=10.0, **sfh_kwargs):
    """
    Build a CSP spectrum by convolving an SSP grid with a star formation history.

    Parameters
    ----------
    wave : ndarray (n_wave,)
        Wavelength array in Angstroms.
    ssp_specs : ndarray (n_ages, n_wave)
        SSP spectra in L_sun / Hz per M_sun formed.
    log_ages : ndarray (n_ages,)
        log10(age / yr) for each SSP, sorted ascending.
    ssp_mass : ndarray (n_ages,)
        Surviving stellar mass fraction [M_sun / M_sun formed].
    ssp_lbol : ndarray (n_ages,)
        log10(Lbol / L_sun) per M_sun formed.
    sfh : str
        Star formation history shape. One of:
        'tau', 'delayed', 'const', 'linear', 'lognorm'.
    tau : float
        e-folding time or width parameter [Gyr].
        For 'lognorm', this is the log-normal sigma.
    t_obs : float
        Galaxy age (time since first star formation) [Gyr].
    **sfh_kwargs
        Extra keyword arguments forwarded to the SFH function
        (e.g. t_peak for 'lognorm').

    Returns
    -------
    spec_csp : ndarray (n_wave,)
        CSP spectrum in L_sun / Hz per M_sun formed.
    mass_living : float
        Surviving stellar mass [M_sun / M_sun formed].
    lbol : float
        log10(Lbol / L_sun) per M_sun formed.
    sfr_now : float
        SFR at t_obs in M_sun / yr (per M_sun total formed).
    """
    if sfh not in SFH_FUNCTIONS:
        raise ValueError(f"sfh must be one of {list(SFH_FUNCTIONS)}")

    sfh_func = SFH_FUNCTIONS[sfh]

    # Linear ages in Gyr
    ages_gyr = 10**log_ages / 1e9       # shape (n_ages,)

    # Only SSPs whose age fits within the galaxy's age
    mask = ages_gyr <= t_obs
    if not mask.any():
        raise ValueError(f"No SSP ages <= t_obs={t_obs} Gyr. "
                         f"Youngest SSP is {ages_gyr.min():.3f} Gyr.")

    tau_gyr   = ages_gyr[mask]          # SSP age in Gyr
    specs_use = ssp_specs[mask]         # (n_valid, n_wave)
    mass_use  = ssp_mass[mask]
    lbol_use  = ssp_lbol[mask]

    # Formation time for each SSP:  t_form = t_obs − tau_ssp
    t_form = t_obs - tau_gyr            # time since SF started when these stars formed

    # SFR at each formation time [arbitrary units — normalized below]
    sfr_vals = sfh_func(t_form, tau=tau, **sfh_kwargs)

    # Trapezoidal bin widths in linear time [Gyr]
    # Each SSP is weighted by the width of the time interval it represents.
    n = len(tau_gyr)
    dt = np.empty(n)
    dt[1:-1] = (tau_gyr[2:] - tau_gyr[:-2]) / 2.0
    dt[0]    = tau_gyr[1]  - tau_gyr[0]      # forward half-step at youngest
    dt[-1]   = tau_gyr[-1] - tau_gyr[-2]     # backward half-step at oldest

    # Raw weights: SFR × Δt [arbitrary × Gyr]
    weights = sfr_vals * dt

    # Normalize to 1 M_sun total formed
    total_formed = weights.sum()
    if total_formed <= 0:
        raise ValueError("SFH integrates to zero over the available age range.")
    weights /= total_formed

    # --- CSP spectrum: weighted sum ---
    spec_csp = weights @ specs_use          # (n_wave,)

    # --- Surviving mass ---
    mass_living = float(weights @ mass_use)

    # --- Bolometric luminosity ---
    lbol = float(np.log10(weights @ 10**lbol_use))

    # --- Current SFR at t_obs ---
    # Evaluate SFR at t_form = t_obs (i.e., stars forming right now, age → 0)
    sfr_at_tobs = float(sfh_func(np.array([t_obs]), tau=tau, **sfh_kwargs)[0])
    # Convert: sfr_now [M_sun/yr] = SFR(t_obs) / (∫SFR dt [Gyr]) / 1e9 [yr/Gyr]
    sfr_now = sfr_at_tobs / (total_formed * 1e9)

    return spec_csp, mass_living, lbol, sfr_now


def sfh_grid(sfh='tau', tau=1.0, t_obs=10.0, n_t=500, **sfh_kwargs):
    """
    Return a finely-sampled (t, SFR) curve for plotting.

    Parameters
    ----------
    sfh, tau, t_obs : same as build_csp.
    n_t : int  — number of time points.

    Returns
    -------
    t   : ndarray (n_t,) — time since SF start [Gyr]
    sfr : ndarray (n_t,) — SFR [normalized to peak = 1]
    """
    t = np.linspace(0, t_obs, n_t)
    sfr = SFH_FUNCTIONS[sfh](t, tau=tau, **sfh_kwargs)
    peak = sfr.max()
    return t, sfr / (peak if peak > 0 else 1)


# -----------------------------------------------------------------------
# Tabular SFH ingestion (Prospector-style), matching FSPS set_tabular_sfh
# -----------------------------------------------------------------------

def build_tabular_sfh(univ_age_gyr, sfr, wave, ssp_specs, log_ages,
                      m_living, m_remnant=None, t_obs_gyr=None):
    """
    Composite spectrum + masses for an externally supplied (tabular) SFH,
    matching FSPS ``set_tabular_sfh(age, sfr)`` + ``get_spectrum(tage=t_obs)``.

    The composite at observation time ``t_obs`` is the age convolution

        F(lambda) = ∫_0^{t_obs} SFR(t') * SSP(lambda, age = t_obs - t') dt'

    integrated (trapezoidal, in linear time) over the SSP's own native age
    grid up to t_obs.  SSP spectra are per Msun formed, so multiplying by
    SFR[Msun/yr] * dt[yr] gives the mass formed in each slice.

    Metallicity: FIXED single Z — the SSP grid is at one [Z/H].  (A Z(t) hook
    would interpolate a per-age metallicity here; not implemented.)

    Parameters
    ----------
    univ_age_gyr : ndarray   age of the universe [Gyr], increasing (FSPS `age`)
    sfr          : ndarray   SFR at each univ_age [Msun/yr] (FSPS `sfr`)
    wave         : ndarray   SSP wavelength grid
    ssp_specs    : ndarray (n_age, n_wave)  SSP spectra (per Msun formed)
    log_ages     : ndarray (n_age,)  SSP log10(age/yr), ascending
    m_living     : ndarray (n_age,)  living stellar mass per Msun formed
    m_remnant    : ndarray (n_age,), optional  remnant mass per Msun formed
    t_obs_gyr    : float, optional   observation time [Gyr]; default univ_age[-1]

    Returns
    -------
    dict with keys: wave, spec, mass_formed, mass_living, mass_remnant,
                    mass_total, sfr_now
    """
    univ_age_gyr = np.asarray(univ_age_gyr, float)
    sfr          = np.asarray(sfr, float)
    log_ages     = np.asarray(log_ages, float)
    if t_obs_gyr is None:
        t_obs_gyr = float(univ_age_gyr[-1])

    ssp_age_yr = 10.0 ** log_ages
    t_obs_yr   = t_obs_gyr * 1e9
    ua_yr      = univ_age_gyr * 1e9

    # Per-SSP weight = mass formed in that SSP's age bin, matching FSPS
    # sfh_weight/intsfwght: integrate SFR(t_obs - age) over each bin, tiling
    # [0, t_obs] fully.  Bin edges are midpoints in linear age; the youngest
    # bin starts at age 0 and the bin overlapping t_obs is clipped at t_obs
    # (older SSPs contribute nothing).  The SSP spectrum is taken constant
    # across its bin (as FSPS does).
    n = len(ssp_age_yr)
    edges = np.empty(n + 1)
    edges[1:-1] = 0.5 * (ssp_age_yr[:-1] + ssp_age_yr[1:])
    edges[0]    = 0.0
    edges[-1]   = ssp_age_yr[-1] + 0.5 * (ssp_age_yr[-1] - ssp_age_yr[-2])

    weight = np.zeros(n)
    for i in range(n):
        lo = max(edges[i], 0.0)
        hi = min(edges[i + 1], t_obs_yr)
        if hi <= lo:
            continue
        ag    = np.linspace(lo, hi, 64)            # age within the bin [yr]
        sfr_a = np.interp(t_obs_yr - ag, ua_yr, sfr, left=0.0, right=0.0)
        weight[i] = np.trapezoid(sfr_a, ag)        # Msun formed in this bin

    spec = (ssp_specs * weight[:, None]).sum(axis=0)
    mass_formed  = float(weight.sum())
    mass_living  = float((m_living * weight).sum())
    mass_remnant = float((m_remnant * weight).sum()) if m_remnant is not None else 0.0
    sfr_now      = float(np.interp(t_obs_gyr, univ_age_gyr, sfr, left=0.0, right=0.0))

    return dict(wave=wave, spec=spec, mass_formed=mass_formed,
                mass_living=mass_living, mass_remnant=mass_remnant,
                mass_total=mass_living + mass_remnant, sfr_now=sfr_now)


if __name__ == "__main__":
    """
    Demo: load the pre-built SSP grid and build CSPs for several SFHs.
    Run with: uv run python csp.py
    """
    import h5py
    import matplotlib.pyplot as plt

    # Load pre-built SSP grid
    gridfile = "ssp_grid_zh+0.00.h5"
    with h5py.File(gridfile, "r") as f:
        wave     = f["wave"][:]
        specs    = f["specs"][:]
        log_ages = f["log_ages"][:]
        mass     = f["mass_living"][:]
        lbol     = f["lbol"][:]

    print(f"Loaded SSP grid: {len(log_ages)} ages, {len(wave)} wavelengths")

    t_obs = 10.0   # 10 Gyr old galaxy

    # Define a set of SFHs to compare
    models = [
        dict(label="tau = 0.5 Gyr",   sfh="tau",     tau=0.5,  color="steelblue"),
        dict(label="tau = 2 Gyr",      sfh="tau",     tau=2.0,  color="royalblue"),
        dict(label="tau = 10 Gyr",     sfh="tau",     tau=10.0, color="navy"),
        dict(label="delayed, tau=3 Gyr",sfh="delayed", tau=3.0, color="tomato"),
        dict(label="constant SFR",     sfh="const",   tau=None, color="seagreen"),
        dict(label="log-normal, peak=2 Gyr", sfh="lognorm", tau=0.5,
             color="darkorange", t_peak=2.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax_spec, ax_sfh, ax_summary = axes

    opt = (wave >= 3000) & (wave <= 10000)

    for m in models:
        kw = {k: v for k, v in m.items()
              if k not in ("label", "color", "sfh", "tau")}
        tau = m.get("tau") or 1.0

        spec, mass_c, lb, sfr = build_csp(
            wave, specs, log_ages, mass, lbol,
            sfh=m["sfh"], tau=tau, t_obs=t_obs, **kw
        )

        ax_spec.plot(wave[opt], spec[opt], lw=0.8,
                     label=m["label"], color=m["color"])

        t_arr, sfr_arr = sfh_grid(sfh=m["sfh"], tau=tau, t_obs=t_obs, **kw)
        ax_sfh.plot(t_arr, sfr_arr, lw=1.5, label=m["label"], color=m["color"])

        ax_summary.scatter([mass_c], [lb], s=60,
                           color=m["color"], label=m["label"], zorder=3)

        print(f"{m['label']:35s}  M_living={mass_c:.3f}  log(Lbol)={lb:.3f}"
              f"  SFR_now={sfr:.2e} M_sun/yr")

    ax_spec.set_xlabel("Wavelength (Å)")
    ax_spec.set_ylabel(r"$L_\nu$ [$L_\odot$ / Hz / $M_\odot$]")
    ax_spec.set_title(f"CSP spectra — [Z/H]=0, t_obs={t_obs} Gyr")
    ax_spec.set_yscale("log")
    ax_spec.legend(fontsize=7)

    ax_sfh.set_xlabel("Time since SF start (Gyr)")
    ax_sfh.set_ylabel("SFR (normalized)")
    ax_sfh.set_title("Star formation histories")
    ax_sfh.legend(fontsize=7)

    ax_summary.set_xlabel(r"$M_\mathrm{living}$ [$M_\odot$]")
    ax_summary.set_ylabel(r"$\log(L_\mathrm{bol}/L_\odot)$")
    ax_summary.set_title("Mass vs luminosity")
    ax_summary.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig("csp_demo.png", dpi=150)
    print("\nPlot saved to csp_demo.png")
