# SPI/VCJ validation — pyfsps vs alf solar-scaled SSPs

Gated regression proving that the **SPI/VCJ empirical path** (`SPILibrary` +
`spigen`) reproduces alf's shipped solar-scaled VCJ SSPs, on exact alf grid
points, before an empirical library is swapped in.

This is the *absolute* check against alf. It proves the machinery. The science
(the Meng Gu comparison) is *differential* — see
[Why the 3 Gyr outlier does not block the library swap](#why-the-3-gyr-outlier-does-not-block-the-library-swap).

Status as of 2026-07-28: **42 pytest checks pass**, drift `0.00e+00` at all 20
grid points.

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

**pyfsps side** — `SPILibrary` + MIST isochrones (default), Kroupa IMF, three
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

## 6. Measured results — fiducial `spi_agb`

|band|med (max over 20)|p95 (max)|worst point|
|---|---|---|---|
|blue 3600–4200|3.097|7.743|3 Gyr, +0.25|
|blue *excl. 2 carve-out pts*|0.636|1.491|9 Gyr, +0.25|
|optical 4200–8800|0.436|0.985|9 Gyr, −1.5|
|NIR 8800–11000|1.191|1.546|9 Gyr, 0.0|
|Mgb|0.273|0.719|—|
|NaD|0.491|0.920|—|

Historical anchor: 9 Gyr / [Z/H] = 0 gives optical **0.228 %** med, NIR
**1.191 %** med / 1.546 % p95 — matching the 2026-05 plot's "optical flat to
±0.5 %, NIR rising to +1.5 %". The port measures the same thing it always did.

Full table: `tests/validation/out/spi_alf/summary.csv` (regenerate with the
script; not committed).

### Overview

![pyfsps SPI (spi_agb) / alf VCJ across the 20-point grid](docs/spi_alf_overview.png)

Rows are ages, columns are [Z/H]; each panel is the fiducial ratio on shared
limits 0.94–1.06 with a dashed line at unity and grey lines at the
blue/optical/NIR band edges (4200 and 8800 Å). The two tinted panels are the
[blue carve-out](#the-blue-carve-out) points, where the excess runs off the top
of the shared scale — that clipping is the whole reason they are carved out.

What the figure shows at a glance:

- the optical is flat on unity everywhere, at every age and metallicity;
- a mild NIR rise (≲ +1.5 %) develops with age, strongest at 9–13.5 Gyr;
- blue-edge scatter below ~3900 Å is present at every point (caveat 1);
- the 3 Gyr row is clean at [Z/H] ≤ −0.5 and breaks only at [Z/H] ≥ 0, which is
  the metallicity dependence expected from a turnoff-age offset (§8).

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

|check|measured max|gate|
|---|---|---|
|optical med|0.436|**0.60 %**|
|optical p95|0.985|**1.30 %**|
|NIR med|1.191|**1.50 %**|
|NIR p95|1.546|**2.00 %**|
|Mgb med|0.273|**0.40 %**|
|Mgb p95|0.719|**1.00 %**|
|NaD med|0.491|**0.70 %**|
|NaD p95|0.920|**1.30 %**|
|blue med — 18 points|0.636|**0.90 %**|
|blue p95 — 18 points|1.491|**2.00 %**|
|blue med — carve-out|3.097|**4.00 %**|
|blue p95 — carve-out|7.743|**9.00 %**|

### The blue carve-out

Exactly two points: **(3 Gyr, [Z/H] = 0.0)** and **(3 Gyr, [Z/H] = +0.25)**.

Enforced by `test_carveout_is_exactly_the_two_approved_points` — adding points
to it must be a deliberate, reviewed act, not a way to quiet a new failure. The
alternative (widening the global blue gate to 4 %/9 %) was rejected because it
would destroy sensitivity at the other 18 points.

## 8. Isochrone provenance — the cause of the carve-out

**Symptom.** At 3 Gyr with [Z/H] ≥ 0 the blue band shows a smooth **+2–3 %
continuum excess**: +3.2 % at 3600–3900 Å decaying to +1.4 % by 4200 Å and
+0.5 % by 4500 Å. Mean ratio > 1 in every sub-band — a coherent tilt, not scatter.

**What it is not.**

- *Not AGB*: identical in all three variants (2.231 / 2.342 / 2.230).
- *Not an interpolation artifact*: pyfsps at log-age 9.45 / 9.4771 / 9.50 gives
  blue mean ratio 1.0414 / 1.0250 / 1.0095. The interpolated value sits exactly
  where linear interpolation puts it.

**Quantified** as a 4000 Å break-strength offset (Balogh Dn4000, [Z/H] = 0):

|age (Gyr)|Dn4000 alf|Dn4000 pyfsps|py/alf|implied Δlog(age)|
|---|---|---|---|---|
|1.0|1.4071|1.4067|0.9997|+0.0007|
|3.0|1.7008|1.6857|0.9911|+0.0258|
|5.0|1.8323|1.8158|0.9910|+0.0237|
|7.0|1.9450|1.9286|0.9916|+0.0188|
|9.0|2.0369|2.0315|0.9973|+0.0055|
|11.0|2.1283|2.1206|0.9964|+0.0072|
|13.5|2.2274|2.2189|0.9962|+0.0076|

pyfsps' break is ~0.9 % weaker than alf's at 3–7 Gyr and only ~0.3–0.4 % weaker
at 1 and 9–13.5 Gyr — equivalent to pyfsps being **~0.02–0.026 dex too young in
effective turnoff age at intermediate ages**. The blue band is where that is
most visible; optical and NIR barely notice it. 3 Gyr is where the sensitivity
peaks, which is why only those points break out.

**Leading hypothesis: MIST version skew.** The VCJ v8 grid was built in
November 2016, most likely against **MIST v1.0**. `$SPS_HOME/ISOCHRONES/MIST/`
carries whatever MIST ships with the current fsps checkout (no version string in
the directory, so this is *not* confirmed). A small turnoff-luminosity/Teff
revision between MIST releases would produce exactly this signature: an
age-shaped, smooth, metallicity-dependent break offset, independent of AGB
treatment and of spectral library.

**Closure test — do not attempt now, documented for later.**

1. Obtain period-correct isochrones: Charlie's 2016-era MIST files on the FASRC
   cluster, or a packaged MIST v1.0 grid.
2. Point `$SPS_HOME/ISOCHRONES/MIST/` (or a copy) at them and re-run
   `spi_alf_validate.py --diagnostic`.
3. Check whether the 3 Gyr blue tilt and the ~0.02 dex Dn4000 offset collapse.

If they do: the carve-out is retired, `CARVEOUT_POINTS` becomes empty, the blue
gate drops to the global 0.90 %/2.00 %, and baselines are regenerated (§10).
If they do not: the hypothesis is wrong and the residual needs a new
explanation — do **not** absorb it by widening gates.

**No fudge was applied.** An age offset of +0.02 dex would close most of this
residual. It was not applied, because nothing in alf's construction justifies
one.

## 9. Why the 3 Gyr outlier does not block the library swap

The alf comparison is **absolute**: pyfsps' isochrones vs VCJ's isochrones from
2016, with everything else held fixed. A provenance offset between two MIST
releases shows up at full strength.

The Meng Gu comparison is **differential**: the same isochrones are used on both
sides, and the quantity of interest is the *ratio* of two SSPs built with
different empirical libraries. An isochrone-provenance offset common to both
sides **cancels in that ratio**.

So the two roles are distinct and both are needed:

- the **absolute-vs-alf gates in this document prove the machinery** — SSP
  construction, IMF weighting, SPI dispatch, normalization, smoothing;
- the **differential comparison is the science**, and it is insensitive to the
  one residual the absolute check cannot close.

A blue-band residual traced to isochrone vintage is therefore not a blocker for
the swap. It *would* be a blocker if it were traced to the spectral-library
dispatch or the SSP integration — which the Dn4000 evidence rules out.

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

|age (Gyr)|blue med/p95|optical med/p95|NIR med/p95|Mgb|NaD|
|---|---|---|---|---|---|
|5.0|1.682 / 4.364|0.112 / 0.323|0.565 / 0.826|0.222|0.164|
|7.0|0.771 / 2.440|0.080 / 0.408|0.842 / 1.173|0.235|0.095|

Both carry the same blue tilt as the 3 Gyr carve-out points, decaying with age —
consistent with §8. They stay out of the gated grid by decision. **If they are
ever added, the blue carve-out must extend to cover 3–7 Gyr at [Z/H] ≥ 0.**

### zplus_diag — the +Z convention probe

Asking pyfsps for `[Z/H] = +0.20` (top of the MILES/SPI library grid,
log10(0.030/0.019) = +0.1984) while alf serves its `+0.25` grid point:

|age (Gyr)|blue med/p95|optical med/p95|NIR med/p95|
|---|---|---|---|
|1.0|2.111 / 4.647|1.208 / 1.844|2.773 / 3.840|
|3.0|5.255 / 12.520|1.325 / 1.763|2.144 / 2.698|
|9.0|2.408 / 7.688|0.831 / 1.321|1.517 / 2.060|
|13.5|2.986 / 6.953|1.133 / 1.657|1.825 / 2.304|

Every value is **worse** than the fiducial `+0.25` run at the same age (fiducial:
blue 0.085–3.097, optical 0.094–0.409, NIR 0.177–1.069). The SPI library clamps
to +0.1984 either way, so the difference is entirely the MIST isochrone
metallicity — and **+0.25 is correct**, confirming `setup.f90` by measurement.

## 12. Known caveats

1. **Blue-edge scatter.** Below ~3700 Å the ratio is intrinsically noisy: the SPI
   grid starts at 3600 Å, alf's at 3590.12 Å, and SPI/IRTF provide no UV
   coverage, so hot stars have zeroed flux there. The blue band's p95 is
   dominated by this edge even at well-behaved points. Do not tighten the blue
   gate without first shrinking the band away from 3600 Å.
2. **AGB variant spread.** Against `spi_agb`, `lancon_agb` differs by ≤0.29 % and
   `no_agb` by ≤1.20 % in optical median; `no_agb` is much worse in the NIR (up
   to 3.5 % med). Only `spi_agb` is gated — the others are recorded so that an
   AGB-routing change is visible, not silently absorbed.
3. **MIST log-age interpolation.** Only 1 Gyr (log-age 9.0) is an exact MIST grid
   age. 3 / 9 / 13.5 Gyr are log-age interpolated between MIST points 0.05 dex
   apart — e.g. 9 Gyr → log-age 9.9542 = 0.915 × 9.95 + 0.085 × 10.00. The
   interpolation was verified linear and well-behaved (§8) and is *not* the cause
   of the 3 Gyr outlier, but it is a real component of the residual at every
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
