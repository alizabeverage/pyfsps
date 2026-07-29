"""
pyfsps — a Python reimplementation of FSPS (Flexible Stellar Population
Synthesis), validated against python-fsps.

Requires the ``SPS_HOME`` environment variable pointing at an FSPS
installation (isochrones + spectral libraries are read from there; no grid
data is bundled).

Quick start
-----------
    import pyfsps
    lib  = pyfsps.C3KLibrary()
    isoc = pyfsps.MISTIsochrones()
    wave, spec, m_living, lbol = pyfsps.build_ssp(zh=0.0, log_age=9.5,
                                                  lib=lib, isoc=isoc)

See the README for the full lever table and the ``examples/`` directory for
worked end-to-end scripts.
"""

# --- SSP / CSP builders (ssp.py is the VALIDATED CORE) ---
from .ssp import build_ssp, build_ssp_grid, imf_weights
from .csp import build_csp, build_tabular_sfh

# --- spectral libraries ---
from .speclib import (C3KLibrary, MILESLibrary, SPILibrary, CWCLibrary,
                     MilesXslLibrary)

# --- isochrone sets ---
from .isochrones import (MISTIsochrones, PadovaIsochrones, get_isochrone_set,
                         filter_phases)

# --- IMFs ---
from .imf import IMF_FUNCTIONS, RAW_IMF_FUNCTIONS

# --- masses (living / remnant / total) ---
from .masses import ssp_masses, native_ssp_masses, remnant_mass

# --- lever & parameter reference (pyfsps.reference.print_reference()) ---
from . import reference

# --- downstream post-processing (also available as ``pyfsps.postprocess``) ---
from . import postprocess
from .postprocess import (smooth_velocity, library_sigma_kms,
                          attenuation_curve, apply_dust, apply_dust_ssp,
                          apply_igm, to_observed_frame)

__all__ = [
    "build_ssp", "build_ssp_grid", "imf_weights",
    "build_csp", "build_tabular_sfh",
    "C3KLibrary", "MILESLibrary", "SPILibrary", "CWCLibrary", "MilesXslLibrary",
    "MISTIsochrones", "PadovaIsochrones", "get_isochrone_set", "filter_phases",
    "IMF_FUNCTIONS", "RAW_IMF_FUNCTIONS",
    "ssp_masses", "native_ssp_masses", "remnant_mass",
    "reference",
    "postprocess", "smooth_velocity", "library_sigma_kms", "attenuation_curve",
    "apply_dust", "apply_dust_ssp", "apply_igm", "to_observed_frame",
]
