# pyfsps

A pure-Python reimplementation of [FSPS](https://github.com/cconroy20/fsps)
(Flexible Stellar Population Synthesis, Conroy+09/10), **validated against
[python-fsps](https://github.com/dfm/python-fsps)** to <1% across
{MIST, Padova} × {C3K, MILES} SSPs (bolometrically exact). It builds SSPs and
composite populations, exposes the full set of TP-AGB / GB levers, and adds
downstream steps (velocity broadening, dust attenuation, IGM + observed frame,
tabular SFHs, mass bookkeeping) — all reproducing what FSPS actually does.

Reads data from an existing FSPS install via `SPS_HOME` (no grids bundled).
MIT-licensed (see [LICENSE](LICENSE)); please cite FSPS and python-fsps.

## Validation & provenance

Every SSP and feature is validated against **python-fsps** (compiled FSPS) as ground truth. The full regression runs from one command:

```bash
python tests/validation/run_all_validation.py
```

It checks the SSP grid ({MIST, Padova} × {C3K, MILES}, logAge 8.0/8.5/9.0/10.0 across the [Z/H] bins) to **<1% and ΔlogL_bol = 0**, plus the five downstream features, and writes `tests/validation/out/regression_report.txt` with the pinned versions.

**Pinned versions the validations ran against:**

| | Version |
|---|---|
| python-fsps | **0.4.7** |
| FSPS (`$SPS_HOME`) | commit **`82a8735`** (`v3.2-61-g82a8735`, 2024-05-31) |

**Remnant IFMR pin:** stellar-remnant masses (and therefore `M_total`) match **this** FSPS build, which uses the Renzini & Ciotti (1993) initial–final mass relation (FSPS PR #74 `remnant_imf`: WD `0.077·M+0.48`, NS `1.4`, BH `0.5·M`; `mlim_ns=8.5`, `mlim_bh=40`). A different FSPS build could ship a different remnant prescription — `M_total` is pinned to the version above, `M_living` is prescription-independent.

## Installation

> **Requires Python ≥ 3.10.** The default macOS `python3` is 3.9 and will
> **not** work — make a venv with 3.10+ first (step 1). pyfsps also reads its
> data from an existing **FSPS** installation; no grids are bundled.

Follow these in order:

**1. Check your Python is ≥ 3.10.**
```bash
python3 --version            # if this is 3.9.x (common on macOS), get a newer one:
                             #   brew install python@3.12   (macOS)   or   pyenv install 3.12
```

**2. Create and activate a virtual environment** with that interpreter.
```bash
python3.12 -m venv .venv     # use your 3.10+ python
source .venv/bin/activate    # Windows: .venv\Scripts\activate
```

**3. Upgrade pip** (required — an old pip cannot do editable installs; see note below).
```bash
python -m pip install --upgrade pip
```

**4. Install pyfsps** (editable) from the repo root.
```bash
pip install -e .                 # add extras if needed:
pip install -e ".[obsframe]"     #   + astropy, for redshift dimming (to_observed_frame)
pip install -e ".[validation]"   #   + python-fsps, to run the FSPS-comparison suite
```

**5. Point `SPS_HOME` at your FSPS install** (get FSPS from
https://github.com/cconroy20/fsps if you don't have it).
```bash
export SPS_HOME=/path/to/fsps    # add this to your shell profile so it persists
```

**6. Verify the install — from OUTSIDE the repo** (importing from the repo root
can succeed via the current directory even if the install failed, hiding a
problem):
```bash
cd /tmp && python -c "import pyfsps; print(pyfsps.__file__)"
```
A correct install prints a path inside your venv's `site-packages`, e.g.
`…/.venv/lib/python3.12/site-packages/pyfsps/__init__.py` (for a plain editable
install it may instead point back into the cloned repo via an `__editable__`
finder — either is fine; a `ModuleNotFoundError` means the install did not take).

**7. Run the quickstart.**
```bash
python examples/quickstart.py
```

### Install troubleshooting

- **`Package 'pyfsps' requires a different Python`** — your interpreter is
  older than 3.10. Redo step 1/2 with a 3.10+ python. (macOS system `python3`
  is 3.9.)
- **`... requires a setuptools-based build` / editable install fails** — this
  means your **pip is too old** (< 21.3, no PEP 660 support), *not* that the
  package is broken. Run step 3 (`python -m pip install --upgrade pip`) and
  reinstall. Do **not** add a `setup.py`; none is needed.

Runtime deps: `numpy`, `scipy`, `h5py`, `matplotlib` (see `requirements.txt`).
`astropy` is optional (only `to_observed_frame`); `fsps` (python-fsps) is only
needed to run the validation suite, not to build SSPs.

## Modules

| Module | What it is |
|---|---|
| `pyfsps.ssp` | **Validated core.** `build_ssp`, `build_ssp_grid` — integrate an isochrone over an IMF against a spectral library. |
| `pyfsps.getspec` | **Validated core.** Per-star spectral dispatch (C3K/MILES, O-/C-rich TP-AGB, post-AGB, WMBasic, circumstellar AGB dust). |
| `pyfsps.isochrones` | MIST and Padova isochrone sets (`MISTIsochrones`, `PadovaIsochrones`) + the MOD_GB TP-AGB levers. |
| `pyfsps.speclib` | Spectral libraries: `C3KLibrary`, `MILESLibrary` (+ optional `SPILibrary`, `CWCLibrary`). |
| `pyfsps.imf` | Kroupa / Chabrier / Salpeter IMFs. |
| `pyfsps.csp` | `build_csp` and `build_tabular_sfh` (Prospector-style tabular SFH). |
| `pyfsps.masses` | `ssp_masses` — living / remnant / total mass bookkeeping. |
| `pyfsps.postprocess` | Downstream ops: velocity broadening, dust attenuation, IGM, observed frame. |
| `pyfsps.reference` | The lever/parameter table (`print_reference()`). |

### Spectral libraries & isochrones

`C3KLibrary` (theoretical, Conroy+16) and `MILESLibrary` (empirical optical) ×
`MISTIsochrones` / `PadovaIsochrones` are the validated, self-contained paths —
they need only `$SPS_HOME`. `SPILibrary` (empirical SPI interpolator,
Villaume+17) is **optional** and requires the external
[`spigen`](https://github.com/villaume/SPI_Utils) package, which is **not**
bundled and **not** needed for MIST/Padova × C3K/MILES; importing it without
`spigen` raises a clear message telling you where to get it. `SPILibrary` uses
`spigen`'s polynomial coefficients but selects regimes per the published
scheme (Villaume+17 Table 1, `dispatch="vcj17"`, default) rather than the
public release's dispatch (`dispatch="spigen"`) — the difference matters for
turnoff stars; see [VALIDATION_SPI.md](VALIDATION_SPI.md) §8.

## Quick start

```python
import pyfsps

lib  = pyfsps.C3KLibrary()          # or MILESLibrary()
isoc = pyfsps.MISTIsochrones()      # or PadovaIsochrones()

# one SSP: solar, ~3 Gyr, Kroupa IMF. spec is L_nu [L_sun/Hz per M_sun formed].
wave, spec, mass_living, lbol = pyfsps.build_ssp(zh=0.0, log_age=9.5, lib=lib, isoc=isoc)

# log_age / [Z/H] need not be on the grid — build_ssp interpolates.
```

See `examples/quickstart.py` and `examples/worked_examples.py` for the full
workflow (dust, broadening, redshift, tabular SFH, masses, a TP-AGB lever).

## Lever & parameter reference

The single table that makes the code self-serve. Canonical source is `pyfsps/reference.py` (also at runtime: `pyfsps.reference.print_reference()`); the block below is generated from it via `tools/sync_reference.py`.

<!-- LEVER-TABLE:BEGIN (generated from pyfsps/reference.py — do not edit here) -->

Each knob's **default**, **effect**, **safe range**, and whether it touches the
**validated SSP core** or is a **safe downstream** step.

- **CORE** — modifies `build_ssp`'s spectrum itself. Only the *default* reproduces
  FSPS / the validated grid. Changing it is a legitimate physics choice, but the
  output is no longer the FSPS-default SSP — re-validate if you need FSPS parity.
- **SAFE** — applied *after* the SSP, off by default. Never touches the core;
  at defaults the output is byte-identical to the validated state.

### 1. TP-AGB / GB levers — `build_ssp(...)`  ·  **CORE** (no-ops at default)

| param | default | applies to | effect | safe range |
|---|---|---|---|---|
| `tpagb_norm_type` | `2` (Padova) | **Padova only** | TP-AGB renorm: `0`=off, `1`=Conroy&Gunn'10 (shifts TP-AGB logL & logT), `2`=Villaume+'14 (down-weights short-lived TP-AGB). MIST ignores it. | {0,1,2} |
| `agb` | `1.0` | all sets | × TP-AGB (phase 5) IMF weights | ~0.5–2 |
| `dell` | `0.0` | all sets | + TP-AGB log₁₀(L/L☉) [dex] | ~−0.4…+0.4 |
| `delt` | `0.0` | all sets | + TP-AGB log₁₀(Teff) [dex] | ~−0.1…+0.1 |
| `pagb` | `1.0` | all sets | × post-AGB (phase 6) IMF weights | ~0–3 |
| `redgb` | `1.0` | all sets | × RGB+CHeB+E-AGB+TP-AGB (phases 2,3,4,5) weights (Padova has only phase 5) | ~0.7–1.3 |

```python
pyfsps.build_ssp(zh=0.0, log_age=9.0, lib=lib, isoc=isoc, agb=0.5)   # halve the TP-AGB
```

### 2. Dust attenuation — `pyfsps.apply_dust_ssp(...)` / `apply_dust(...)`  ·  **SAFE**

| param | default | effect | safe range |
|---|---|---|---|
| `dust_type` | `0` | curve: `0`=power-law, `1`=CCM89 MW, `2`=Calzetti (2000) | {0,1,2} |
| `dust2` | `0.0` | diffuse V-band optical depth τ_V (**all** stars) | 0–2 |
| `dust1` | `0.0` | birth-cloud τ_V on **young** stars (< `dust_tesc`), power law | 0–3 |
| `dust_index` | `−0.7` | power-law slope (`dust_type=0`) | −1.0…0.0 |
| `dust1_index` | `−1.0` | birth-cloud power-law slope | −1.3…−0.7 |
| `dust_tesc` | `7.0` | log₁₀(age/yr) young/old split (10 Myr) | 6.5–7.5 |
| `mwr` | `3.1` | R_V for `dust_type=1` | 2.5–5.5 |

### 3. Velocity broadening — `pyfsps.smooth_velocity(...)`  ·  **SAFE** — TWO PATHS

Convolves **by** `sigma_kms`; does **not** subtract library resolution.
- **(A) FSPS-matching:** `smooth_velocity(wave, spec, sigma)` — reproduces `sigma_smooth` (library res + σ in quadrature). Compare-to-FSPS only.
- **(B) Physical:** subtract library resolution first — `sig = sqrt(target² − library_sigma_kms("miles", wave)²)`, then `smooth_velocity(wave, spec, sig)`.

A MILES model already sits at **~64 km/s**; path (A) to a 200 km/s target gives ~210 km/s — **over-smooths by ~64 km/s**. Use (B) to fit real galaxies. (C3K is higher resolution; error smaller but non-zero.)

### 4. Redshift + IGM — `pyfsps.apply_igm(...)`, `pyfsps.to_observed_frame(...)`  ·  **SAFE**

| entry point | params | effect |
|---|---|---|
| `apply_igm` | `(wave, spec, zred, igm_factor=1.0)` | Madau (1995) IGM; `igm_factor` scales τ (1.0 nominal); `wave` rest-frame |
| `to_observed_frame` | `(wave, spec_lnu, zred, cosmology=None)` | λ→λ(1+z); f_ν=(1+z)L_ν/(4π d_L²); default `FlatLambdaCDM(H0=70, Ω_m=0.3)` (needs `astropy`) |

### 5. Tabular SFH — `pyfsps.build_tabular_sfh(...)`  ·  **SAFE**

`build_tabular_sfh(univ_age_gyr, sfr, wave, ssp_specs, log_ages, m_living, m_remnant=None, t_obs_gyr=None)` — Prospector-style composite over an SSP grid, matching FSPS `set_tabular_sfh`. Single fixed Z. Returns spectrum + `{mass_formed, mass_living, mass_remnant, mass_total, sfr_now}`.

### 6. Mass bookkeeping — `pyfsps.ssp_masses(...)`  ·  **SAFE**

`ssp_masses(zh, log_age, isoc, imf_name='kroupa')` → `{formed=1.0, living, remnant, total}`. `total` matches FSPS `stellar_mass` with `add_stellar_remnants=1` (Renzini & Ciotti 1993 IFMR, pinned to the FSPS build in the provenance section); `living` is prescription-independent.

<!-- LEVER-TABLE:END -->

## Design notes

**SSP units**: `L_nu` in L_sun/Hz per solar mass of stars formed, matching python-fsps convention (`peraa=False`).

**Age interpolation**: `build_ssp` accepts any `log_age`. If it falls between MIST grid points it builds two SSPs and linearly interpolates the spectra, mass, and Lbol.

**Metallicity interpolation**: The spectral library grid is interpolated to the requested `[Z/H]` in log-flux space, matching FSPS's `sps_setup.f90`. Critically, `[Z/H]` is computed relative to each library's own solar metallicity — C3K uses Z_sol=0.0134, not MIST's 0.0142 — so that MIST solar ([Z/H]=0) maps exactly to the C3K solar file with no interpolation error.

**SPI normalization**: SPI spectra are trained on Lbol-normalized flux (F_nu/L_bol [1/Hz]). `get_star_spectrum` multiplies by `10^logl` to get L_nu [L_sun/Hz]. The C3K fallback (for stars outside SPI's parameter range) uses the same normalization via `F_nu/L_bol = 4π F_nu_surface / (sigma_SB T^4)`.

**Spectral library dispatch** (matching FSPS `getspec.f90`):
- Hot stars (log Teff > 4.35): WMBasic grid
- O-rich TP-AGB (phase=5, log Teff < 3.6, C/O ≤ 1): Lancon & Mouhcine (2002)
- C-rich TP-AGB (phase=5, log Teff < 3.6, C/O > 1): Aringer et al. (2009)
- Post-AGB (phase=6, log Teff ≥ 4.699): Rauch (2003)
- Everything else: C3K or SPI

## Running the validation

Two tiers, depending on how much of FSPS you have installed:

- **Lightweight byte-identity test** — needs only `pyfsps` + **one** `python-fsps`
  (the default MIST+C3K build) and `$SPS_HOME`:
  ```bash
  python tests/mist_baseline.py check      # must report max rel diff 0.000e+00
  ```
  `tests/mist_baseline.npz` is a **frozen reference** committed with the repo (it
  is not regenerated — that would make the test circular). It was generated
  against the FSPS build pinned above; the test warns clearly if your
  `$SPS_HOME` FSPS differs, so a mismatch reads as "your FSPS data differs from
  mine," not "the code is broken."

- **Full-grid validation** — reproduces {MIST,Padova}×{C3K,MILES}. Requires four
  compiled `python-fsps` builds (one per isochrone×library pair). Point
  `PYFSPS_FSPS_BUILDS` at a directory containing `mist_miles/`, `pdva_miles/`,
  `pdva_c3k/` (each a venv with the matching FSPS build; `mist_c3k` uses the
  current interpreter). Then:
  ```bash
  python tests/validation/run_all_validation.py
  ```

- **SPI/VCJ regression** — gated comparison of the optional `SPILibrary` path
  against alf's shipped solar-scaled VCJ SSPs on 20 exact alf grid points.
  Needs `spigen`, `alfalpha` and `$ALFA_INFILES` in addition to `$SPS_HOME`;
  **skips cleanly** when any of those is missing, so it never breaks a portable
  install.
  ```bash
  python -m pytest tests/test_spi_alf_regression.py -v
  ```
  Baselines, gates, measured numbers and known caveats: [VALIDATION_SPI.md](VALIDATION_SPI.md).

## Dependencies

- `numpy`, `scipy`, `h5py`, `matplotlib`
- `astropy` — only for `postprocess.to_observed_frame` (cosmological dimming; `FlatLambdaCDM(H0=70, Ω_m=0.3)`). Everything else runs without it.
- `fsps` (python-fsps) — only for the validation/comparison scripts, not for building SSPs
- `SPS_HOME` must point to an FSPS installation containing `ISOCHRONES/{MIST,Padova}/` and `SPECTRA/{C3K,MILES}/` (plus `dust/dusty/`, `dust/`, and the AGB/hot-star spectra used by `getspec.py`)
- For SPI (optional): `SPI_Utils` (spigen)
- For alfalpha comparisons (optional): `alfalpha` with `ALFA_INFILES` set

See `requirements.txt` for pinned versions.
