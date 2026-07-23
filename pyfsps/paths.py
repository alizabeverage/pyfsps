"""
paths.py
--------
Resolve FSPS data directories from the ``SPS_HOME`` environment variable.

All grid data (isochrones, spectral libraries, AGB/hot-star spectra) is read
directly from an existing FSPS install pointed to by ``SPS_HOME``.  Nothing is
bundled into this repository.

Every data path in the package should be built from :func:`sps_home` so that a
missing ``SPS_HOME`` fails loudly with one consistent message, rather than
silently producing a relative path that later dies with a confusing
``FileNotFoundError``.
"""

import os


def sps_home():
    """
    Return the FSPS root directory from ``$SPS_HOME``.

    Raises
    ------
    EnvironmentError
        If ``SPS_HOME`` is unset or empty.  The message mirrors the historical
        check in ``speclib.py`` so behaviour is consistent across the package.
    """
    home = os.environ.get("SPS_HOME", "")
    if not home:
        raise EnvironmentError(
            "SPS_HOME environment variable is not set. Point it at your FSPS "
            "installation, e.g.  export SPS_HOME=/path/to/fsps  (see the FSPS "
            "docs: https://github.com/cconroy20/fsps)."
        )
    return home


def isochrones_dir(subdir):
    """Return ``$SPS_HOME/ISOCHRONES/<subdir>`` (e.g. ``"MIST"``, ``"Padova"``)."""
    return os.path.join(sps_home(), "ISOCHRONES", subdir)


def spectra_dir(subdir):
    """Return ``$SPS_HOME/SPECTRA/<subdir>`` (e.g. ``"C3K"``, ``"AGB_spectra"``)."""
    return os.path.join(sps_home(), "SPECTRA", subdir)
