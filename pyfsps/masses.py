"""
masses.py
---------
Stellar-remnant masses and full mass bookkeeping, replicating FSPS
add_remnants.f90 (Renzini & Ciotti 1993 initial-final mass relations).

Reports, per solar mass FORMED:
    m_formed  = 1.0
    m_living  = mass in living stars (isochrone, IMF-weighted; = FSPS mass with
                add_stellar_remnants=0)
    m_remnant = mass locked in WD + NS + BH remnants
    m_total   = m_living + m_remnant  (= FSPS stellar_mass with add_stellar_remnants=1)

Nothing here touches the SSP spectrum.
"""

import numpy as np
from scipy.integrate import quad

from .imf import RAW_IMF_FUNCTIONS, M_LOW, M_HIGH

MLIM_BH = 40.0    # FSPS mlim_bh
MLIM_NS = 8.5     # FSPS mlim_ns


def _int_xi(xi, m1, m2):
    """integral of xi(m) dm  (number of stars)."""
    if m2 <= m1:
        return 0.0
    return quad(lambda m: xi(np.array([m]))[0], m1, m2)[0]


def _int_mxi(xi, m1, m2):
    """integral of m*xi(m) dm  (mass)."""
    if m2 <= m1:
        return 0.0
    return quad(lambda m: m * xi(np.array([m]))[0], m1, m2)[0]


def remnant_mass(maxmass, imf_name="kroupa", m_low=M_LOW, m_high=M_HIGH):
    """
    Remnant mass per solar mass formed, matching FSPS ADD_REMNANTS.

    ``maxmass`` = the maximum initial mass still ALIVE (max mini on the
    isochrone at this age); stars above it have evolved off and left remnants.

    Prescription (Renzini & Ciotti 1993):
      BH  (M > 40)          : remnant = 0.5 * M
      NS  (8.5 < M <= 40)   : remnant = 1.4 Msun
      WD  (M <= 8.5)        : remnant = 0.077*M + 0.48 Msun
    Normalized (like the IMF weights) by  ∫ m*xi dm  over [m_low, m_high].
    """
    xi = RAW_IMF_FUNCTIONS[imf_name]
    imfnorm = _int_mxi(xi, m_low, m_high)          # FSPS "+10" normalization

    mass = 0.0
    # BH: [max(mlim_bh, maxmass), m_high] -> 0.5*M
    mlo = min(max(MLIM_BH, maxmass), m_high)
    mass += 0.5 * _int_mxi(xi, mlo, m_high) / imfnorm

    # NS: only if maxmass <= mlim_bh; [max(mlim_ns, maxmass), min(mlim_bh, m_high)] -> 1.4 each
    if maxmass <= MLIM_BH:
        mlo = min(max(MLIM_NS, maxmass), m_high)
        mass += 1.4 * _int_xi(xi, mlo, min(MLIM_BH, m_high)) / imfnorm

    # WD: only if maxmass <= 8.5; [maxmass, min(mlim_ns, m_high)] -> 0.077*M + 0.48
    if maxmass <= 8.5:
        mlo = min(maxmass, m_high)
        mhi = min(MLIM_NS, m_high)
        mass += 0.48 * _int_xi(xi, mlo, mhi) / imfnorm
        mass += 0.077 * _int_mxi(xi, mlo, mhi) / imfnorm

    return mass


def native_ssp_masses(zh, isoc, imf_name="kroupa"):
    """
    Per-native-age SSP masses at (on-grid) [Z/H]=zh.

    Returns (log_ages, m_living, m_remnant) arrays.  m_living matches
    build_ssp's mass_living exactly (same imf_weights + modify_gb_weights path).
    """
    from .ssp import imf_weights
    allisoc = isoc.read_isochrone_file(zh)
    ages = np.array(sorted(allisoc))
    m_liv = np.zeros(len(ages))
    m_rem = np.zeros(len(ages))
    for k, a in enumerate(ages):
        d = allisoc[a]
        w = imf_weights(d["mini"], imf_name)
        # match build_ssp's weighting (MOD_GB at default levers)
        w, _, _ = isoc.mod_gb(w, d["phase"], d["logl"], d["logt"], a, zh)
        m_liv[k] = float(np.sum(w * d["mact"]))
        m_rem[k] = remnant_mass(float(d["mini"].max()), imf_name)
    return ages, m_liv, m_rem


def ssp_masses(zh, log_age, isoc, imf_name="kroupa"):
    """
    All mass components for one SSP at (zh, log_age), per Msun formed, as a
    dict: {formed, living, remnant, total}.  Interpolates linearly in log(age)
    between native grid ages (as build_ssp does for mass_living).
    """
    ages, m_liv, m_rem = native_ssp_masses(zh, isoc, imf_name)
    if log_age <= ages[0]:
        liv, rem = m_liv[0], m_rem[0]
    elif log_age >= ages[-1]:
        liv, rem = m_liv[-1], m_rem[-1]
    else:
        i = int(np.searchsorted(ages, log_age))
        f = (log_age - ages[i-1]) / (ages[i] - ages[i-1])
        liv = (1 - f) * m_liv[i-1] + f * m_liv[i]
        rem = (1 - f) * m_rem[i-1] + f * m_rem[i]
    return {"formed": 1.0, "living": float(liv), "remnant": float(rem),
            "total": float(liv + rem)}
