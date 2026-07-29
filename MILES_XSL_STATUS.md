# MILES_XSL — status

Differential comparison of Meng Gu's MILES+XSL hybrid empirical library
(`MilesXslLibrary`) against the validated SPI/VCJ path. The phase-2 SPI/VCJ
gates are untouched; the new library carries no gates. All figures/tables
regenerate into `tests/validation/out/miles_xsl/`.

Branch: `miles-xsl`. Not merged.

## Library (Step 0)

C3K-container FSPS HYBRID grid: 80 logt × 14 logg × 13 [Fe/H], 8835 pts,
1500–25000 Å vacuum, pre-smoothed to σ = 100 km/s constant in velocity.
[Fe/H] = −2.50…+0.50 (Δ0.25), α/Fe = 0.0. Z_sol = 0.0134 (README), so labels
are [Z/H] on the C3K solar scale → `delta_zh = 0` (label matching).
Comparison floor σ = 100 km/s (no sharpening possible).

Coverage is not a filled rectangle: the hot + low-gravity corner is populated
only in the UV (1500–3600 Å) and zeroed redward. Guarded in getspec Branch 5
(`partial_coverage`, opt-in; C3K/MILES/SPI byte-identity preserved,
MIST/C3K check = 0.000e+00).

## Empirical envelope (Step 1.5, `miles_xsl_characterize.py`)

C3K-fill (machine agreement, ≤0.1%) only in the hot corner:
dwarfs empirical to ~25000–28000 K, giants to ~9500–19000 K. The MSTO
(6000–8500 K) and the RGB are XSL-observed. Cool giants (Teff < 4000 K) deviate
from C3K by 11–89 % (molecular bands).

## Per-star (Step 2, `miles_xsl_compare_star.py`)

MILES_XSL vs SPI at identical (Teff, logg, Z), both σ = 100 km/s, median
|ratio−1| %:

| star | Teff | blue | optical | NIR-a | NIR-b |
|---|---|---|---|---|---|
| cool giant | 3108 | 51.8 | 21.7 | 37.2 | 21.3 |
| K giant | 3909 | 8.3 | 4.4 | 12.8 | 14.4 |
| G giant | 4513 | 8.1 | 2.0 | 4.2 | 5.1 |
| subgiant | 5492 | 2.6 | 1.7 | 1.4 | 3.9 |
| 6500 K dwarf | 6500 | 3.5 | 1.2 | 1.4 | 1.4 |
| 7500 K dwarf | 7500 | 1.6 | 1.0 | 1.2 | 4.1 |
| 8500 K dwarf | 8500 | 8.0 | 2.0 | 1.1 | 2.9 |

## Flux-fraction audit (Step 3, `miles_xsl_audit.py`)

Band flux fraction by category, solar, spi_agb=True. Theoretical
(C3K-fill for MXL, C3K-fallback for SPI) = 0.0 % in blue/optical/NIR-a at every
age for both libraries: the optical/NIR light is entirely empirically covered.
MSTO (6000–9500 K) → 93 % of blue at 0.5 Gyr, 0 % at 9 Gyr (turnoff below
6000 K). Cool giants (Teff < 4000 K) → 15–18 % of NIR-a at 1 Gyr, 36 % at 9 Gyr.
SPI and MXL fractions agree to <1 % (same isochrone), so band differentials are
library differences.

## SSP differential vs stored SPI baselines (Step 4, `miles_xsl_ssp_diff.py`)

MXL SSP / stored pyfsps SPI SSP, same isochrone+IMF, spi_agb=True. Median / p95
|ratio−1| %:

| band | typical med | largest med | worst point |
|---|---|---|---|
| blue | 2–3 | 4.79 | t01 [Z/H]=−0.5 |
| optical | 1–2 | 4.34 | t01 [Z/H]=−0.5 |
| NIR-a | 0.7–2 | 6.11 | t01 [Z/H]=−0.5 |
| NIR-b (quarantined) | 1–3 | 7.34 | t01 [Z/H]=−0.5 |

Blue p95 reaches 6–13 % (blue-edge scatter below 4000 Å).

## Attribution (Step 5, `miles_xsl_attribution.py`)

Signed decomposition D = U/U_a − 1, U−1 = Σ F_i (r_i−1), closes to ≤2e-14 %.

worst point — 1 Gyr, [Z/H]=−0.5: anchor U_a−1 = −10.3 %; normalized D =
blue −5.1 %, optical +2.8 %, NIR-a +6.2 %. Driver concentrated at the
main-sequence turnoff (7000–8600 K, logg 4.2–4.3, phase 0); the RGB contributes
~0. Turnoff dwarfs are XSL-observed (not fill). The band sign flip
(blue negative, NIR-a positive) is the SED tilt of the turnoff dwarfs after the
−10.3 % anchor removal.

control — 9 Gyr, solar: anchor U_a−1 = +0.2 %; D = blue −2.2 %, optical −0.3 %,
NIR-a −0.1 %. Spread along the lower RGB/turnoff; NIR-a driven by the RGB clump
(4600 K, logg 2.3, phase 3).

Anchor offset is metallicity-dependent: −10.3 % at [Z/H]=−0.5, +0.2 % at solar.
Correction to the Step-4 note: the differential is not a broad giant-branch
slope; at young/sub-solar it is the MS turnoff.

## Three-way vs alf (Step 6, `miles_xsl_threeway.py`)

Phase-2 chain, 3600–11000 Å. alf is VCJ-built; SPI-vs-alf is partly circular.
Read as: MXL differs from the VCJ family by (mxl); the family agrees internally
to (spi). NIR-a median |ratio−1| %:

- SPI-vs-alf: 0.03–0.96 (family internal agreement).
- MXL-vs-alf: 0.34–6.11.

MXL-vs-alf < SPI-vs-alf at 4 points, all NIR, all sub-solar:
t03 [Z/H]=−1.5 (NIR-a, NIR-b), t09 [Z/H]=−1.0 (NIR-b),
t09 [Z/H]=−0.5 (NIR-a, NIR-b), t13.5 [Z/H]=−0.5 (NIR-a, NIR-b).

Carve-out points (3 Gyr [Z/H]≥0): SPI-vs-alf blue 0.42/0.63 % (the
isochrone-provenance offset of VALIDATION_SPI §8, which afflicts both libraries
identically); MXL blue 1.73/2.18 %.

## spi_agb = True for MILES_XSL builds

The audit shows the cool-giant/AGB corner (dominant in old-age NIR) is
empirically covered by MILES_XSL, and matching the stored SPI baseline's
spi_agb=True makes the SSP ratio isolate the library difference rather than
mixing in an AGB-routing difference. Phase-5 C-rich stars (C/O > 1) have no
carbon-star spectra in MILES_XSL and take the nearest cool-giant grid point;
their flux fraction is small.

## Metallicity zeropoint (checked, resolved)

XSL stellar parameters are from Arentsen+2019, derived with ULySS full-spectrum
fitting against the MILES interpolator, so XSL [Fe/H] is on the MILES scale.
SPI/VCJ is also MILES-tied in the optical (Villaume+2017), so both libraries
share the same [Fe/H] zeropoint; delta_zh = 0 for both is consistent.
Empirical check (miles_xsl_fit_harness.py): no single Δ[Z/H] collapses the
XSL/SPI difference — best shift is ~0 and scatters in sign across points
(−0.06…+0.04), so there is no systematic metallicity-definition offset. A
plausible 0.15 dex zeropoint would explain ≤13 % of the SED differential at
2–13 Gyr. The differences are genuine library differences, not relabeling.
Open confirmation for Meng: whether she took the XSL DR [Fe/H] as-is (no
zeropoint correction) and [α/Fe]=0 throughout.

## Age–metallicity degeneracy (fit harness)

Cross-library fit — fit one library's SSP with the other's grid
(miles_xsl_fit_harness.py):
- age+[Z/H] free: recovered age biased +0.2…+4 Gyr (older), growing with age,
  along the age–metallicity degeneracy; recovered [Z/H] ~0.15 dex low.
- [Z/H] fixed at truth (`--fix-zh`): age bias collapses to ≲0.3 Gyr at
  intermediate ages (−0.2…+0.3 Gyr, slightly young), growing to 0.4–0.9 Gyr at
  8–11 Gyr where age sensitivity saturates.

So the large free-fit age bias is the degeneracy, not the library. At matched,
externally-known metallicity the two libraries recover ages within ~0.1–0.3 Gyr
over most of the range. Implication for the cluster test: fix or prior [Z/H]
from the cluster's independent [Fe/H]; the library-induced age difference is
then sub-Gyr. Self-fit recovers input exactly (harness validated).

## Open items blocked on Meng

- NIR-b (10000–11000 Å): sampled at 300 km/s/pix (below Nyquist for σ = 100).
  All NIR-b numbers are reported but quarantined pending confirmation of the
  sampling/resolution.
- AGB provenance: whether the cool-giant/TP-AGB corner is empirical data or fill
  in the delivery, and the C-rich treatment.
- Fill grid identity: which theoretical grid fills the non-empirical corners
  (assumed C3K by the seam map's machine agreement).
- `.res` = 100.0 read as σ_v [km/s] (FSPS convention); not documented.
- Vacuum wavelengths: measured (−4 km/s vs vacuum C3K), not documented.
