r"""pyfsps — lever & parameter reference (SINGLE SOURCE OF TRUTH).

This module's docstring below is the canonical lever/parameter table.  The
"Lever & parameter reference" section of README.md is GENERATED from it — do
not edit the table in two places.  After editing this docstring, regenerate the
README block with:

    python tools/sync_reference.py

Access the table at runtime with ``pyfsps.reference.print_reference()``.
"""

# The canonical table (markdown).  Everything between the fences is what gets
# injected into README.md and printed by print_reference().
REFERENCE = r"""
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
"""


def print_reference():
    """Print the full lever & parameter reference table to stdout."""
    print(REFERENCE)


if __name__ == "__main__":
    print_reference()
