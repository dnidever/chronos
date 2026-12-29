# Chronos overnight work, 2026-12-29

Branch `fit-rewrite` in `~/projects/chronos`. **Nothing committed.** Tempest work lives in
`/home/group/davidnidever/chronos/` (Python: `doppler_validation/env`).

## Code changes made overnight
| Change | Where | Why |
|---|---|---|
| Multi-start refinement (best cells of the coarse scan) | `magfit.fit(nstart=6)` | a single start got stuck at the age edge (Gaia-3 smoke case) |
| Likelihood-based coarse scan (1000 stars, errors +0.05 mag) | `MagLikelihood.coarse_scan_like`, `fit(coarse_like=True)` | NGC 3201 / NGC 6656 fits landed in wrong basins (μ≈17–18) |
| Precomputed isochrone interpolation | `isochrone.FastInterp`, `IsoGrid(..., fast=True)` | 0.44 ms vs 103 ms per isochrone; agrees to 0.001–0.003 mag |
| Unresolved-binary model | `MagLikelihood(binaries=True)`, `fit(binaries=True)` | flat q=0.1–1; fitted fraction is intrinsic (selection-normalized) |
| Bright limit in the selection function | `brightlim=` | Gaia GC catalogs are cut at G≈13.5 |
| Max evolutionary phase option | `fit(maxlabel=3)` | test without the model HB (PARSEC HB is red; many GCs have blue HBs) |
| MS→RGB label continuity | `_CONTINUOUS` gets (1,3) | MIST grids have no SGB label |
| Differential reddening (fitted σ(A_V), rank-one covariance term) | `fit(diffred=True)` → column `dav`; `simulate_cluster(dav=)` | spread in reddening inflated scatter 10–20× |
| Bug: binary model + coarse scan | `coarse_scan` | 5-tuple unpacked into 3; ValueError was swallowed, every cell skipped |

## Synthetic tests (100 random clusters, 1500 members + 300 field, G≤20.5)
Robust scatter, correct model (log age / [M/H] / A_V / μ):
- one CMD (G,RP): 0.0032 / 0.0093 / 0.0065 / 0.0043
- Gaia 3 bands:   0.0016 / 0.0037 / 0.0026 / 0.0017
- Gaia + 2MASS:   0.0006 / 0.0016 / 0.0009 / 0.0006  → 5–7× better than one CMD
- No bias; Hessian error widths 0.56–1.26; emcee errors conservative (0.27–0.93).

30% binaries — distance bias (one CMD / Gaia3 / all5):
- single-star model: −0.023 / −0.016 / −0.008; cluster fraction low by 0.05–0.16; error widths 1.3–3.9
- binary model:      −0.009 / −0.005 / −0.002; cluster fraction right; binary fraction −0.08 / −0.04 / −0.008

Model mismatch (MIST v1.2 data, PARSEC fit, DECam; MIST→MIST control is perfect):
- log age −0.04 to −0.06, μ +0.07 to +0.08, [M/H] −0.02 to −0.08; 30–60× statistical errors
- griz reduces scatter vs g,i; **adding u makes it worse** (models disagree in u)

## Differential reddening (60 cases, Gaia 3 bands)
- σ(A_V)=0.1 without the term: scatter log age / [M/H] / μ = 0.034 / 0.089 / 0.031 → with it 0.010 / 0.024 / 0.014
- recovered σ(A_V): 0.032 / 0.087 / 0.187 for 0.05 / 0.1 / 0.2 (slightly low; σ_sys floor absorbs some); 0 when there is none
- GCs: gaia3 low-red unchanged (σ(A_V) ~0.03); one CMD gets worse (σ(A_V) absorbs sequence width, Δμ +0.29) → don't use with 2 bands
- high-red/bulge: A_V scan to 5 + σ(A_V): Δμ +0.41 → +0.22 but only 4/18 within 0.3 mag; still fail (colour-dependent Gaia extinction, crowding)

## Reproducibility
Run A rerun with the current code (`synth/out3`, 700/700 ok) matches run A to the third decimal.
(186 of its cases first crashed after I synced the diffred code mid-run; that bug was fixed and they were rerun.)

## Gaia EDR3 globular clusters (47 catalogs; 28 with E(B−V)<0.3, excl. ω Cen)
Outside one half-light radius, 13.5≤G≤19.5, ≤8000 stars. Versus Harris (2010):
- Gaia 3 bands: Δμ = +0.09 (scatter 0.09), ΔA_V = +0.03 (0.10), median age 12.5 Gyr, [M/H]−[Fe/H] = +0.05 (0.31)
- one CMD:      Δμ = +0.14 (0.19); 11/28 pin at the lowest grid metallicity (3/28 with three bands)
- faint limit 19.0 / 18.5: distances change by ≤0.02 → incompleteness is not the cause of the offset
- binary model: changes Δμ by 0.01
- bulge / high-reddening clusters fail (A_V>2 beyond the scan, differential reddening)
- HB test (maxlabel=3, no HB/AGB in the model): Gaia3 Δμ +0.08 but scatter 0.12 (vs 0.09) and [M/H] scatter 0.42; one CMD worse (+0.25) → keep the default (HB included)

## Baumgardt & Vasiliev (2021) comparison (added 2026-12-29, after the user's OK)
Table parsed from the BV21 database page into `validation/gc/bv21_distances.txt` (167 clusters); `compare_bv21.py`.
- Gaia 3 bands: fit − BV21 = +0.030 (scatter 0.069) — better than Harris − BV21 itself (−0.031, scatter 0.081)
- one CMD: +0.138 (0.098); binary model gaia3 +0.066 (0.092); diffred gaia3 +0.063 (0.075)
- outliers +0.14 to +0.22: NGC 288, 362, 1851, 2808, 6205, 6715; unchanged without the HB, mostly fitted young (log age ≈ 10.0)
  → age–distance degeneracy at the turnoff / scaled-solar models, not the HB

## Old (nearest-point) vs new method, same 700 catalogs (added 2026-12-29)
`synth/run_nearest.py` → `out_nearest` (with field), `out_nearest_rej` (3σ rejection), `out_nearest_nofield` (members only); `compare_methods.py`. 4 + ~3 core-h.
- with field stars: old biased (log age +0.18 to +0.26, [M/H] −0.5 to −1.0, μ −0.1 to −0.3); 70–80% have |Δμ|>0.1; rejection barely helps
- members only: old unbiased but scatter ≈0.10 log age, 0.11 mag μ, 0.23–0.28 [M/H] — and does NOT improve with more bands
- new (with field): 20–100× smaller scatter, improves 5× from one CMD to five bands → the likelihood is what lets extra bands help

## Outputs
- Paper draft: `~/papers/chronos/paper/ms.tex` → `ms.pdf` (compiles; figures in `figures/`, table from `figures/tab_sims.txt`)
- Tempest: `synth/{out (v1), out2 (A), out3 (A rerun, current code), out_bin (B), out_mcmc (C)}`,
  `mismatch/out`, `gc/{out_v2, out_g19, out_g185, out_bin, out_ml3}`, `figs/`
- Scripts: `validation/{synth,gc,mismatch}/`

## Core-hours
v1 20.6, A 11.7, A rerun 21.4, B 26.2, C 26.2, mismatch 16.6, diffred synth ≈ 3.5, GC runs ≈ 30 → ≈ 155 core-h, all on `unsafe`.

## Open items / need your call
- Commit the branch (and push / PR) — yours to approve.
- Ages could be compared with VandenBerg et al. (2013) next.
- Next model upgrades the GC results point to: α-enhanced grid, colour-dependent extinction coefficients (needed for bulge clusters).
- Intro references in the draft are placeholders.
