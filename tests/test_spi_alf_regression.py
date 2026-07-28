"""
Gated regression for the SPI/VCJ path: pyfsps SPILibrary SSPs vs alf's
solar-scaled VCJ SSPs on 20 exact alf grid points.

PRIMARY gate   drift — every array must reproduce the committed npz baseline
               in tests/validation/baselines/spi_alf/ to spi_alf_validate.DRIFT_TOL.
BACKSTOP gate  band medians/p95 of |ratio-1| per spi_alf_validate.GATES.

Only the fiducial variant (spi_agb) is gated; lancon_agb and no_agb are built
and recorded by the standalone script but deliberately not asserted here.

This module SKIPS cleanly whenever the optional SPI/alf stack is unavailable
(no SPS_HOME, no ALFA_INFILES, no spigen, no alfalpha, or no committed
baselines), so it never breaks the portable pyfsps install.

    cd ~/Software/pyfsps
    SPS_HOME=$HOME/Software/fsps ALFA_INFILES=$HOME/Software/alfalpha/infiles/ \
      .venv/bin/python -m pytest tests/test_spi_alf_regression.py -v

Baselines are never written by this test.  Regeneration is deliberate and
manual -- see VALIDATION_SPI.md.
"""
import os
import sys
import importlib.util

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
VALDIR = os.path.join(HERE, "validation")


def _env_problem():
    """Why this validation cannot run, or None.

    Deliberately avoids importing pyfsps/alfa so that a missing SPS_HOME
    produces a clean skip rather than a collection error.
    """
    if not os.environ.get("SPS_HOME"):
        return "SPS_HOME is not set"
    infiles = os.environ.get("ALFA_INFILES")
    if not infiles:
        return "ALFA_INFILES is not set"
    if not os.path.isdir(infiles):
        return f"ALFA_INFILES does not exist: {infiles}"
    if importlib.util.find_spec("spigen") is None:
        return "spigen (SPI_Utils) is not installed"
    alfalpha = os.environ.get("PYFSPS_ALFALPHA",
                              os.path.expanduser("~/Software/alfalpha"))
    if alfalpha not in sys.path:
        sys.path.insert(0, alfalpha)
    if importlib.util.find_spec("alfa") is None:
        return f"alfalpha is not importable from {alfalpha}"
    return None


_PROBLEM = _env_problem()
if _PROBLEM:
    pytest.skip(f"SPI/VCJ validation unavailable: {_PROBLEM}",
                allow_module_level=True)

if VALDIR not in sys.path:
    sys.path.insert(0, VALDIR)
import spi_alf_validate as sav  # noqa: E402

if not os.path.isdir(sav.BASELINES) or not any(
        f.endswith(".npz") for f in os.listdir(sav.BASELINES)):
    pytest.skip(f"no committed SPI baselines in {sav.BASELINES}",
                allow_module_level=True)


# ---------------------------------------------------------------------------
# Shared expensive setup: SPI library + alf VCJ grid, built once per session.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def spi_env():
    return sav.load_environment()


@pytest.fixture(scope="session")
def point_cache():
    return {}


def _point(pt, spi_env, point_cache):
    """Build (and memoize) one grid point's three variants."""
    if pt not in point_cache:
        lib, libs, grids = spi_env
        point_cache[pt] = sav.compute_point(pt[0], pt[1], grids, lib, libs)
    return point_cache[pt]


def _id(pt):
    return sav.tag(pt[0], pt[1])


# ---------------------------------------------------------------------------
# PRIMARY gate
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pt", sav.GRID, ids=_id)
def test_no_drift_from_baseline(pt, spi_env, point_cache):
    """Every array reproduces the committed baseline.

    This is the gate that protects the SPI path across a spectral-library
    swap: it catches changes far below the band-statistic noise floor.
    """
    res = _point(pt, spi_env, point_cache)
    drift, per_array = sav.check_drift(res, pt[0], pt[1])
    worst = max(per_array, key=per_array.get)
    assert drift <= sav.DRIFT_TOL, (
        f"{_id(pt)}: baseline drift {drift:.3e} > {sav.DRIFT_TOL:.0e} "
        f"(worst array: {worst}). If this change is intended, regenerate "
        f"deliberately with --write-baseline and commit -- see VALIDATION_SPI.md."
    )


# ---------------------------------------------------------------------------
# BACKSTOP gate
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pt", sav.GRID, ids=_id)
def test_band_gates(pt, spi_env, point_cache):
    """Fiducial spi_agb residuals stay inside the approved per-band gates."""
    res = _point(pt, spi_env, point_cache)
    st = res["_stats"][sav.FIDUCIAL]
    gates = sav.gates_for(pt[0], pt[1])

    violations = []
    for band, lim in gates.items():
        for stat in ("med", "p95"):
            val = st[f"{band}_{stat}"] * 100.0      # percent
            if val > lim[stat]:
                violations.append(f"{band}_{stat} = {val:.3f}% > {lim[stat]:.2f}%")
    assert not violations, f"{_id(pt)}: " + "; ".join(violations)


# ---------------------------------------------------------------------------
# Guards on the gate table itself
# ---------------------------------------------------------------------------
def test_baselines_present_for_every_grid_point():
    missing = [sav.tag(a, z) for a, z in sav.GRID
               if not os.path.exists(sav.baseline_path(a, z))]
    assert not missing, f"missing committed baselines: {missing}"


def test_carveout_is_empty():
    """The blue carve-out was retired 2026-07-28 after the (3 Gyr, [Z/H]>=0)
    blue tilt was traced to the public spigen dispatch misclassifying
    log g 3.5-4.0 stars (fixed by SPILibrary dispatch="vcj17", per
    Villaume+17 Table 1).  Re-adding a carve-out point must be a deliberate,
    reviewed act with a diagnosed cause -- never a way to quiet a failure."""
    assert sav.CARVEOUT_POINTS == set()
