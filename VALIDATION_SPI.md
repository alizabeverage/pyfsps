# SPI/VCJ validation — pyfsps vs alf solar-scaled SSPs

Gated regression proving that the **SPI/VCJ empirical path** (`SPILibrary` +
`spigen`) reproduces alf's shipped solar-scaled VCJ SSPs, on exact alf grid
points, before an empirical library is swapped in.

This is the *absolute* check against alf. It proves the machinery. The science
(the Meng Gu comparison) is *differential* — see
[Why the 3 Gyr outlier does not block the library swap](#why-the-3-gyr-outlier-does-not-block-the-library-swap).

Status as of 2026-07-28 (evening): **42 pytest checks pass**, drift `0.00e+00`
at all 20 grid points, **blue carve-out retired** — the (3 Gyr, [Z/H] ≥ 0)
anomaly was diagnosed and fixed the same day (§8): the public `spigen` release
misclassifies log g 3.5–4.0 turnoff stars as giants, contrary to Villaume+17
Table 1.  `SPILibrary` now defaults to the published scheme
(`dispatch="vcj17"`), and every point meets the global gates.

---

## 1. Environment

```bash
export SPS_HOME=$HOME/Software/fsps
export ALFA_INFILES=$HOME/Software/alfalpha/infiles/
```

| Requirement | Where | Needed for |
|---|---|---|
| `$SPS_HOME` | `~/Software/fsps` | MIST isochrones, C3K fallback, AGB/hot-star libraries |
| `$ALFA_INFILES` | `~/Software/alfalpha/infiles/` | the 35 VCJ `.s100` files + Kroupa cache |
| `spigen` | `~/Software/SPI_Utils` (editable install) | the SPI polynomial |
| `alfalpha` | `~/Software/alfalpha` | `alfa.grids.Grids` reader |

`alfalpha` is located via `$PYFSPS_ALFALPHA`, defaulting to `~/Software/alfalpha`.
None of this is required for the portable pyfsps install — the regression skips
cleanly when any piece is absent.

## 2. Commands

```bash
cd ~/Software/pyfsps
```

Gated regression (this is what CI runs):

```bash
SPS_HOME=$HOME/Software/fsps ALFA_INFILES=$HOME/Software/alfalpha/infiles/ .venv/bin/python -m pytest tests/test_spi_alf_regression.py -v
```

Standalone script — same gates, full printed table, plots, summary CSV:

```bash
SPS_HOME=$HOME/Software/fsps ALFA_INFILES=$HOME/Software/alfalpha/infiles/ .venv/bin/python tests/validation/spi_alf_validate.py
```

Ungated diagnostics (5/7 Gyr age points, +Z convention probe):

```bash
SPS_HOME=$HOME/Software/fsps ALFA_INFILES=$HOME/Software/alfalpha/infiles/ .venv/bin/python tests/validation/spi_alf_validate.py --diagnostic
```

Runtime: ~80 s for the 42 pytest checks (the SPI library tabulation and the alf
grid load are session-scoped and happen once).

### Layout

| Path | Committed? | Contents |
|---|---|---|
| `tests/test_spi_alf_regression.py` | yes | the pytest gate |
| `tests/validation/spi_alf_validate.py` | yes | metric, gates, script runner |
| `tests/validation/baselines/spi_alf/*.npz` | **yes — 20 frozen baselines** | `wave`, `alf`, `pyfsps_<variant>`, `ratio_<variant>` |
| `docs/spi_alf_overview.png` | yes | the overview figure embedded below |
| `tests/validation/out/spi_alf/` | no (gitignored) | per-point plots, `summary.csv`, `diagnostics.csv` |

**Figures show the fiducial `spi_agb` variant only.** `lancon_agb` and `no_agb`
are still built, measured and written to `summary.csv` at every point — so an
AGB-routing change stays visible in the table — they are simply not drawn.

Rebuild the overview alone (no `SPS_HOME`/alfalpha needed, it reads the
committed baselines):

```bash
.venv/bin/python tests/validation/spi_alf_validate.py --overview-only
```

## 3. Ground-truth provenance

alf ships 35 SSP files:

```
$ALFA_INFILES/VCJ_v8_mcut0.08_t{age}_Z{z}.ssp.imf_varydoublex.s100
```

- **VCJ v8**, file dates **5 Nov 2016**, 32,564,412 bytes each.
- Ages: 1, 3, 5, 7, 9, 11, 13.5 Gyr.
- **Kroupa = column `kroupa_index + 1` = 74** (`imf1=1.3`, `imf2=2.3`;
  `alfa/grids.py::get_kroupa_index`).
- Rows `nstart:nend` = `99:5830` → wavelength **3590.12–11079.6 Å, 5731 pts**.
- alfalpha reads the Kroupa slice from the cache `VCJ_Kroupa_alfa.npy`; it is
  byte-equivalent to slicing the `.s100` files.

### The `Zp0.2` / `+0.25` finding

The filename tag and the physical grid value **do not match**, and alf itself is
the authority. From `~/Software/alf/src/setup.f90`:

```fortran
line 51:  charz  = (/'m1.5','m1.0','m0.5','p0.0','p0.2'/)
line 52:  charz2 = (/'-1.50','-1.00','-0.50','+0.00','+0.25'/)
line 202: sspgrid%logzgrid = (/-1.5,-1.0,-0.5,0.0,0.25/)
```

So the file named `Zp0.2` **is alf's [Z/H] = +0.25 grid point** — the name is
truncated to one decimal. `alfalpha/alfa/grids.py:227` replicates this
(`logzgrid = [-1.5, -1.0, -0.5, 0.0, 0.25]`). We therefore ask **both** codes
for `[Z/H] = +0.25` at the top of the grid. This is confirmed by measurement,
not just by code reading — see [zplus_diag](#zplus_diag-the-z-convention-probe).

### No alf-side interpolation

Every gated point is an exact alf grid point in **both** age and metallicity, so
`RegularGridInterpolator` returns the stored model unchanged. All residual is
pyfsps-side plus the shared post-processing.

## 4. Method

**pyfsps side** — `SPILibrary` (default `dispatch="vcj17"`: the Villaume+17
Table 1 regime-selection scheme — dwarf/giant split at log g 3.5, cool/warm at
4000 K, hot stars 6000–12000 K, hard boundaries; see §8 for why this and not
the public `spigen` dispatch) + MIST isochrones (default), Kroupa IMF, three
AGB variants:

| variant | meaning | gated |
|---|---|---|
| `spi_agb` | AGB routed through the SPI polynomial (`spi_agb=True`) | **yes — fiducial** |
| `lancon_agb` | Lançon & Mouhcine O-rich AGB library (pyfsps default) | no, recorded |
| `no_agb` | AGB excluded (`exclude_phases=[5]`) | no, recorded |

**Post-processing** (unchanged from the original 2026-05 `compare_spi_alf.py`):
F_ν → F_λ, log-λ resample at `dlnλ = 1e-4`, quadrature-subtract the native
library resolution (MILES FWHM 2.54 Å below 7500 Å, IRTF 4.0 Å above) to reach
σ = 100 km/s via segmented `gaussian_filter1d`, then interpolate onto alf's grid.

**alf side** — `Grids(inst_res=0)`, so the grid keeps its native 100 km/s.
`get_model` calls `smoothspec(inres=100, resolution=100)` → `sigma = 0` →
`smooth_vel_fft` returns the spectrum uninterpolated. No extra broadening.

**Metric** — median-normalize both over **4900–5100 Å** (the old single 5000 Å
point was sensitive to which pixel landed there), then median and p95 of
`|ratio − 1|` in:

| region | range (Å) |
|---|---|
| blue | 3600–4200 |
| optical | 4200–8800 |
| NIR | 8800–11000 |
| Mgb | 5160–5190 |
| NaD | 5880–5910 |

## 5. Gated grid

Ages {1, 3, 9, 13.5} Gyr × [Z/H] {−1.5, −1.0, −0.5, 0.0, +0.25} = **20 points**.
All five alf metallicities are used; 5, 7 and 11 Gyr are deliberately left out
of the gate (5 and 7 are recorded as ungated diagnostics below).

## 6. Measured results — fiducial `spi_agb`, `dispatch="vcj17"`

|band|med (max over 20)|p95 (max)|worst point|
|---|---|---|---|
|blue 3600–4200|0.633|1.412|3 Gyr, +0.25|
|optical 4200–8800|0.355|0.796|9 Gyr, −1.5 / −1.0|
|NIR 8800–11000|1.048|1.255|9 Gyr, −0.5|
|Mgb|0.133|0.436|—|
|NaD|0.269|0.564|—|

Anchor: 9 Gyr / [Z/H] = 0 gives optical **0.092 %** med, NIR **0.846 %** med /
1.125 % p95.

For the record, the same grid under the public `spigen` dispatch (the original
2026-07-28 morning run, and the construction the 2026-05 plots used): blue max
3.097/7.743 at (3 Gyr, +0.25), optical 0.436/0.985, NIR 1.191/1.546 — with the
blue excess confined to 3–7 Gyr at [Z/H] ≥ 0.  The `vcj17` dispatch improved
every band at every age (it never traded one band against another — the
signature that separated it from all the relabeling hypotheses, §8).

Full table: `tests/validation/out/spi_alf/summary.csv` (regenerate with the
script; not committed).

### Overview

![pyfsps SPI (spi_agb) / alf VCJ across the 20-point grid](docs/spi_alf_overview.png)

Rows are ages, columns are [Z/H]; each panel is the fiducial ratio on shared
limits 0.94–1.06 with a dashed line at unity and grey lines at the
blue/optical/NIR band edges (4200 and 8800 Å).

What the figure shows at a glance:

- the optical is flat on unity everywhere, at every age and metallicity;
- a mild NIR rise (≲ +1 %) develops with age, strongest at 9–13.5 Gyr;
- blue-edge scatter below ~3900 Å is present at every point (caveat 1);
- no panel runs off the shared scale — the (3 Gyr, [Z/H] ≥ 0) blue excess that
  originally forced a carve-out was eliminated by the `vcj17` dispatch (§8).

## 7. Approved gates

Approved 2026-07-28. Percent, `|ratio − 1|`. Set from measured maxima plus
~35–40 % headroom.

### Primary — drift

```
DRIFT_TOL = 1e-6      max |new − baseline| per array, all variants, all points
```

Measured drift on a clean rebuild is **exactly `0.00e+00`** at all 20 points, so
this gate carries enormous headroom for platform/BLAS variation while still
catching any real change. **This is the gate that protects the SPI path across a
library swap** — it detects changes far below the band-statistic noise floor.
The band gates are a backstop for the case where a baseline is legitimately
regenerated.

### Backstop — bands (fiducial variant only)

Gate values are the ones approved 2026-07-28 (set from the morning run's
measured maxima + headroom) and were deliberately left unchanged when the
`vcj17` dispatch landed — the new measured maxima sit well inside them, which
is extra regression margin, not slack to be re-tuned.

|check|measured max (vcj17)|gate|
|---|---|---|
|blue med|0.633|**0.90 %**|
|blue p95|1.412|**2.00 %**|
|optical med|0.355|**0.60 %**|
|optical p95|0.796|**1.30 %**|
|NIR med|1.048|**1.50 %**|
|NIR p95|1.255|**2.00 %**|
|Mgb med|0.133|**0.40 %**|
|Mgb p95|0.436|**1.00 %**|
|NaD med|0.269|**0.70 %**|
|NaD p95|0.564|**1.30 %**|

### The blue carve-out — RETIRED

The original gates carried a documented exception at (3 Gyr, 0.0) and
(3 Gyr, +0.25), where the blue band showed a +2–3 % excess (4 %/9 % gates).
It was retired the same day after the excess was traced to the public `spigen`
dispatch and eliminated by `dispatch="vcj17"` (§8).  The mechanism remains in
`spi_alf_validate.py` with `CARVEOUT_POINTS = set()`, and
`test_carveout_is_empty` pins it empty — re-adding a point must be a
deliberate, reviewed act with a diagnosed cause, never a way to quiet a new
failure.

## 8. The blue carve-out: diagnosis and fix (CLOSED 2026-07-28)

**Symptom.** Under the public `spigen` dispatch, at 3 Gyr with [Z/H] ≥ 0 the
blue band showed a smooth **+2–3 % continuum excess** (+3.2 % at 3600–3900 Å
decaying to +0.5 % by 4500 Å) — a coherent tilt, not scatter — with weaker
counterparts at 5 and 7 Gyr (1.68 % and 0.77 % med).  Equivalently, a Dn4000
deficit of ~0.9 % at 3–7 Gyr vs ~0.3 % at 1 and 9–13.5 Gyr.

**The exclusion chain.** Every input-side hypothesis was eliminated by direct
measurement before the cause was found:

| hypothesis | test | verdict |
|---|---|---|
| AGB treatment | 3 variants | identical excess — excluded |
| isochrone file | md5 vs Charlie's copy (`98e7238a…`, byte-identical) | excluded |
| MIST version (v1.0 grid vs v1.2) | SSPs rebuilt from exact-age MIST v1.2 `.iso` files (`isochrones_exact/`); turnoffs agree to ≤5 K at matched ages | excluded |
| age relabel (incl. node-vs-exact) | Δlog(age) sweep | full-spectrum tilt: closes blue only by opening NIR — excluded |
| [Z/H] relabel (incl. the +0.025 dex Z_sol convention) | Δ[Z/H] sweep | same trade-off — excluded |
| age-interpolation method | SSP from EEP-interpolated isochrone vs spectral mix | ~15–20 % contributor only |
| SPI grid tabulation vs direct eval | forced BaSeL-grid bilinear | 2–3× *worse* blue — excluded |

The decisive datum: at 5 Gyr the exact age sits on a MIST node and the two
MIST versions agree to 2 K, yet the excess persisted — so it lived in the
**per-star spectral assignment**, not in any input.

**The cause.** The public `SPI_Utils` (`spigen`) release classifies stars as
dwarfs vs giants at **log g = 4.0**.  The published interpolation scheme —
Villaume+17 (ApJS 230, 23) Table 1, "Valid ranges for SPI interpolation" —
puts the boundary at **log g = 3.5** (with warm dwarfs *trained* on
log g 3.0–5.75 and warm giants only up to 4.0; the printed table's dwarf/giant
interpolating-log g cells are transposed, but the training ranges fix the
reading unambiguously).  The 3–7 Gyr turnoff and subgiant stars occupy exactly
the disputed strip (log g 3.75–4.0, 5500–6600 K): the public code hands them
the giant-trained polynomials, evaluated at the very edge of their training
range, which over-brightens their blue continuum by several percent.  A
one-seam probe (moving only the log g split) collapsed the excess **and**
improved the optical and NIR at every age — the unique intervention that never
traded one band against another, which no input-side relabeling could do.

**The fix.** `SPILibrary` now implements the Villaume+17 Table 1 scheme as its
default (`dispatch="vcj17"`: split at log g 3.5, cool/warm at 4000 K, hot
stars 6000–12000 K with log g < 5, hard boundaries); the public behavior is
kept as `dispatch="spigen"` for comparison.  Result at the former carve-out
points: blue 2.231 → **0.425** and 3.097 → **0.633** med; the 5/7 Gyr
diagnostic anomalies collapsed too (1.68 → 0.095, 0.77 → 0.387).  All 20
points pass the global gates; the carve-out is retired.

**No-fudge accounting.** The change is one classification rule, replaced by
the rule published by the code's own authors, chosen over the alternative
scheme *before* gating on measured grounds (Table-1-hard beat the blend-keeping
hybrid nearly everywhere).  Nothing was tuned against alf: the boundary value
(3.5) comes from the paper, not from a fit — a boundary sweep was explicitly
rejected.

**Residual caveat.** The paper is silent on blending between regimes, and the
public release's smooth Teff blends came from somewhere; Alexa Villaume's
production SPI code remains the gold standard for the exact scheme and would
also settle the printed table's cell transposition.  If it ever surfaces and
differs in a way that matters, that is a deliberate dispatch change +
baseline regeneration (§10), not a quiet edit.

## 9. Division of labor with the library swap

The alf comparison is **absolute** and proves the machinery — SSP
construction, IMF weighting, SPI dispatch, normalization, smoothing; the
Meng Gu comparison is **differential** (same isochrones and construction on
both sides) and is the science.  §8 is a case study in why the absolute check
earns its keep: the one residual it exposed turned out to be *in the
spectral-library dispatch itself* — precisely the class of error a
differential comparison would silently carry on both sides.

## 10. Regenerating baselines

Baselines are **never** written automatically, and **never** on failure. There
is no auto-heal path. Regeneration is deliberate:

```bash
cd ~/Software/pyfsps
SPS_HOME=$HOME/Software/fsps ALFA_INFILES=$HOME/Software/alfalpha/infiles/ .venv/bin/python tests/validation/spi_alf_validate.py --write-baseline
```

Then:

1. **Inspect the diff before committing.** `git diff --stat` shows which of the
   20 `.npz` changed. A regeneration that touches points you did not expect to
   change is a red flag, not a formality.
2. Re-run the gated check to confirm it now passes:
   `... .venv/bin/python -m pytest tests/test_spi_alf_regression.py -v`
3. Commit the `.npz` files **together with the change that justifies them**, and
   say in the commit message *what* changed physically and *why* the new numbers
   are correct. A baseline commit with no physical justification is a silenced
   regression.
4. If the band gates moved materially, update §7 in this file in the same commit.

The baselines are exempted from `.gitignore` by an explicit negation:

```
!tests/validation/baselines/spi_alf/*.npz
```

20 files, ~5.6 MB total.

## 11. Ungated diagnostics

Recorded, never asserted. Reproduce with `--diagnostic`; written to
`tests/validation/out/spi_alf/diagnostics.csv`.

### Extra age points (5 and 7 Gyr, [Z/H] = 0, `spi_agb`)

|age (Gyr)|blue med/p95|optical med/p95|NIR med/p95|
|---|---|---|---|
|5.0|0.095 / 0.424|0.054 / 0.377|0.614 / 0.832|
|7.0|0.387 / 1.009|0.059 / 0.347|0.629 / 0.882|

Under the old `spigen` dispatch these carried the same blue excess as the
carve-out points (1.68 % and 0.77 % med) — it was their at-node persistence
that localized the cause to per-star assignment (§8).  With `vcj17` they sit at
the level of the gated points; they stay out of the gated grid by decision, and
adding them would now need no special handling.

### zplus_diag — the +Z convention probe

Asking pyfsps for `[Z/H] = +0.20` (top of the MILES/SPI library grid,
log10(0.030/0.019) = +0.1984) while alf serves its `+0.25` grid point:

|age (Gyr)|blue med/p95|optical med/p95|NIR med/p95|
|---|---|---|---|
|1.0|2.083 / 4.587|1.274 / 1.853|2.801 / 3.889|
|3.0|3.071 / 7.314|1.120 / 1.558|2.012 / 2.630|
|9.0|2.953 / 7.555|0.974 / 1.408|1.917 / 2.551|
|13.5|3.419 / 7.343|1.294 / 1.740|2.190 / 2.750|

(values re-measured under `dispatch="vcj17"`, 2026-07-28 evening)

Every value is **worse** than the fiducial `+0.25` run at the same age (fiducial
blue ≤0.633, optical ≤0.355, NIR ≤1.048). The SPI library clamps
to +0.1984 either way, so the difference is entirely the MIST isochrone
metallicity — and **+0.25 is correct**, confirming `setup.f90` by measurement.

## 12. Known caveats

1. **Blue-edge scatter.** Below ~3700 Å the ratio is intrinsically noisy: the SPI
   grid starts at 3600 Å, alf's at 3590.12 Å, and SPI/IRTF provide no UV
   coverage, so hot stars have zeroed flux there. The blue band's p95 is
   dominated by this edge even at well-behaved points. Do not tighten the blue
   gate without first shrinking the band away from 3600 Å.
2. **AGB variant spread.** Against `spi_agb`, `lancon_agb` differs by ≤0.31 % and
   `no_agb` by ≤1.19 % in optical median; `no_agb` is much worse in the NIR.
   Only `spi_agb` is gated — the others are recorded so that an AGB-routing
   change is visible, not silently absorbed.
3. **MIST log-age interpolation.** Only 1 Gyr (log-age 9.0) is an exact MIST grid
   age. 3 / 9 / 13.5 Gyr are log-age interpolated between MIST points 0.05 dex
   apart — e.g. 9 Gyr → log-age 9.9542 = 0.915 × 9.95 + 0.085 × 10.00. The
   interpolation is linear and well-behaved; an isochrone-space interpolation
   probe (§8) bounded the method's contribution at ~0.4 % blue at the worst
   mid-gap point, a real but minor component of the residual at every
   non-1 Gyr point.
4. **SPI metallicity clamping.** The MILES/SPI library grid tops out at
   [Z/H] = +0.1984, so at the +0.25 grid point the *library* is clamped there
   while the *isochrone* is at +0.25. This is pyfsps behaviour
   (`interp_speclib_to_zh` never extrapolates), and §11 shows it is the right
   choice, but it means the +0.25 column is not a pure test of the library.
5. **`delta_zh` is 0 for all libraries.** C3K, MILES and SPI all label-match
   ([Z/H] = 0 → the library's own solar point). A stale comment claiming +0.025
   dex for `SPILibrary` was corrected at `pyfsps/ssp.py:402` as part of this work.

## 13. History

| date | event |
|---|---|
| 2026-05-19 | first SPI-vs-alf ratio plots (`spi_alf_ratio_zoom.png`) |
| 2026-05-28 | one-point visual check at 9 Gyr / [Z/H]=0, no numeric metric, no gate |
| 2026-07-23 | package reorg; scratch scripts moved out of the repo |
| 2026-07-28 | ported to `tests/validation/`, metric defined, 20-point grid measured, gates approved, pytest wired in |
| 2026-07-28 | blue carve-out diagnosed by exclusion (isochrone bytes/version/age/method all measured out) → public `spigen` log g 4.0 dwarf/giant split vs Villaume+17 Table 1's 3.5; `dispatch="vcj17"` implemented as `SPILibrary` default; carve-out retired; baselines regenerated |
