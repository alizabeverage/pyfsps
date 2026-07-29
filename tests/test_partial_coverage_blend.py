"""
Regression test for the getspec Branch 5 partial-coverage blend
(``partial_coverage`` libraries such as MilesXslLibrary).

Motivation: MILES_XSL's hot + low-gravity corner is populated only in the UV
(1500-3600 A) and zeroed redward.  getspec's original per-spectrum all-zero
guard does not catch such partial spectra, so a UV-only corner would be blended
into the bilinear interpolation as valid zero — dragging down the optical/NIR
flux of any bracketed star.  The fix blends per-wavelength over nonzero corners
only.  These tests use a synthetic UV-only corner (no data files needed) and
assert:

  1. a partial_coverage library removes the redward zero-contamination;
  2. a normal library is unchanged (still contaminates — proving the fix is
     opt-in and cannot alter the byte-identical C3K/MILES/SPI paths).
"""
import sys
import os
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pyfsps.getspec import get_star_spectrum, GSIG4PI


# --- synthetic 2x2 (logg, logt) grid with one UV-only corner ---------------
LOGT_GRID = np.array([3.80, 3.90])       # ~6310-7940 K
LOGG_GRID = np.array([4.00, 4.50])
NSPEC = 10
UV = slice(0, 3)      # "UV" pixels (nonzero in the partial corner)
RED = slice(3, NSPEC)  # "redward" pixels (zero in the partial corner)


def _speclib_z():
    """(NLOGG, NLOGT, NSPEC): three full corners = 1.0, the [klo+1, jlo+1]
    corner (high logt, high logg) UV-only."""
    grid = np.ones((2, 2, NSPEC), dtype=np.float64)
    grid[1, 1, RED] = 0.0                # UV-only corner
    return grid


def _libs(partial):
    main = SimpleNamespace(lbol_normalized=False, partial_coverage=partial)
    return SimpleNamespace(logt_grid=LOGT_GRID, logg_grid=LOGG_GRID, _main=main)


def _star_in_cell(logt=3.85, target_logg=4.25, logl=0.0):
    """Pick mact so the Stefan-Boltzmann logg lands at target_logg (interior),
    giving the UV-only corner a strictly positive bilinear weight."""
    # loggi = log10(GSIG4PI * mact / lbol) + 4*logt  ->  solve for mact
    lbol = 10**logl
    mact = lbol * 10**(target_logg - 4.0 * logt) / GSIG4PI
    return dict(mact=mact, logl=logl, logt=logt, phase=0.0, ffco=0.0)


def _eval(partial):
    star = _star_in_cell()
    return get_star_spectrum(
        speclib_z=_speclib_z(), libs=_libs(partial),
        orich_logt_z=None, wmbasic_z=None, feh=None, spi_agb=False, **star)


def test_partial_coverage_removes_redward_contamination():
    spec = _eval(partial=True)
    # All valid corners are 1.0, so after renormalization the spectrum must be
    # flat: the UV-only corner contributes only in the UV and is excluded (with
    # weight renormalized) redward — no step at the coverage boundary.
    assert np.all(spec > 0)
    assert np.allclose(spec, spec[0], rtol=1e-12), \
        "spectrum should be flat: valid corners all equal, no coverage step"


def test_normal_library_still_contaminates():
    spec = _eval(partial=False)
    # Without the flag, the UV-only corner is blended as valid zero, so redward
    # pixels are reduced by exactly that corner's bilinear weight (t*u).
    w_uv = 0.5 * 0.5   # t=u=0.5 at the chosen interior point
    assert spec[RED].mean() < spec[UV].mean(), "normal path must still contaminate"
    assert np.isclose(spec[RED].mean() / spec[UV].mean(), 1.0 - w_uv, rtol=1e-6), \
        "redward reduction should equal the UV-only corner's weight"


def test_full_coverage_blend_matches_plain_bilinear():
    """With no zeros anywhere, the partial_coverage blend must be bit-identical
    to plain bilinear — the guarantee that it is a no-op for fully-covered
    stars (the vast majority)."""
    grid = np.empty((2, 2, NSPEC))
    rng = np.random.default_rng(0)
    for ig in range(2):
        for it in range(2):
            grid[ig, it] = rng.uniform(0.5, 2.0, NSPEC)
    star = _star_in_cell()
    kw = dict(orich_logt_z=None, wmbasic_z=None, feh=None, spi_agb=False, **star)
    a = get_star_spectrum(speclib_z=grid, libs=_libs(True), **kw)
    b = get_star_spectrum(speclib_z=grid, libs=_libs(False), **kw)
    assert np.allclose(a, b, rtol=0, atol=1e-15)
