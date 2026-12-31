# Overnight report, 2026-12-30

Everything below ran on Tempest (`unsafe` partition), about 30 core-hours in all.
Code is on the local branch `overnight-2026-12-30` (not pushed). The paper changes are pushed to Overleaf.

## 1. Why six globular clusters are 0.14–0.22 mag too far

The outliers against Baumgardt & Vasiliev (2021) are NGC 288, 362, 1851, 2808, 6205 (M13) and 6715 (M54).
They are fitted with distances 0.14–0.22 mag too large and [M/H] too low (M13: −2.19 vs Harris −1.54).

| Test | Result |
|---|---|
| **Blending.** C* (corrected BP/RP excess, Riello+2021) rebuilt from G/BP/RP. | Between 1 and 2 rh, 88–100% of the stars in the dense outliers are >3σ blended (median 13–36σ); clean only beyond ~3 rh. A 3σ C* cut, r>3 rh, or r>2 rh plus the C* cut each change the outliers by ≤0.07 mag. **Not the cause.** |
| **Faint limit** (19.0, 18.5). | NGC 288/362/1851/2808 unchanged. M13 improves (+0.20 → +0.08). M54 becomes unstable (turnoff past the limit; it sits on the Sgr nucleus). |
| **Distance fixed at BV21.** | ΔlnL = 250–670 worse for five outliers (56 for M54): the data strongly prefer the larger distance. |
| **Isochrone interpolation.** Each grid node rebuilt from its neighbors, at twice the real spacing. | MS and RGB colors within 0.005 mag, turnoff within ~0.04 mag in G. Between real nodes the error is a few mmag. **Not the cause.** |
| **Ridge lines at the BV21 distance.** | The fits get sensible [M/H] (M13 −1.32 = [Fe/H] + 0.2 α-correction), but the observed MS below the turnoff is bluer than PARSEC. The offset grows to −10 to −45 mmag in G−RP at M_G = 4–5 in most clusters, and the outliers are at the large end. The free fit absorbs this with lower [M/H] plus a larger distance. |
| **Metallicity pattern.** | NGC 288, 362, 1851 and 2808 all have [Fe/H] between −1.24 and −1.15. NGC 5904 and 6723 (−1.27, −1.12) are offset by +0.07 to +0.08. The most metal-poor clusters and 47 Tuc are near 0. |

**Conclusion (revised the same day, see section 5):** not a problem with the method or the data selection. The overnight conclusion, a PARSEC-specific color problem, did not survive the test with other grids: the six clusters stay too far with every grid.

## 2. Optimizer fix

- The fixed-distance test found two fits where the free solution was worse than the fixed one: NGC 4590 (gaia3) and NGC 6254 (cmd2). The optimizer had stopped short at the edge of the metallicity grid, because points outside the grid returned 1e30.
- **Fix** (`magfit.fit`):
  - out-of-bounds points are evaluated at the clipped point plus a smooth penalty;
  - the two best distinct starts are polished;
  - a final restart catches a collapsed simplex.
- **Results:**
  - NGC 4590 gains +22 in lnL and NGC 6254 +8.3. Every other GC fit is within ±0.6 in lnL.
  - The 700-case synthetic suite gives identical bias, scatter and pulls, with 26% less CPU (15.8 vs 21.4 core-h).
  - GC statistics are unchanged: gaia3 fit − BV21 = +0.031 (0.069), cmd2 +0.138 (0.098).

## 3. Code

- `MagLikelihood` gives clear errors for empty or mismatched input. Before, a cluster with no stars beyond 3 rh crashed with an IndexError.
- `tests/test_core.py`:
  - 8 fast tests, including the Sherman–Morrison term against a brute-force full covariance (agrees to 1e-8);
  - 1 slow end-to-end fit (`pytest -m slow`, ~9 min).
  - All 9 pass. `setup.cfg` now points pytest at `tests/`; it used to point at a template's doctests.
- `CHANGES.rst`: 1.1.0 (unreleased). The version number is still 1.0.17, for you to bump at release.
- `chronos.py`: fixed an invalid-escape warning.
- Validation:
  - `gc/run_gc.py`: new options `CHRONOS_CSTAR`, `CHRONOS_RMIN`, `CHRONOS_FIXMU=bv21`, `CHRONOS_BANDSETS`;
  - new scripts `gc/compare_tests.py`, `gc/diag_ridge.py` and `interp/leave_one_out.py`;
  - new figures `fig_gc_compare` and `fig_gc_ridge`.

## 4. Paper (pushed to Overleaf)

- **Introduction:** real citations replace the placeholder: Tolstoy & Saha, Dolphin, von Hippel, Naylor & Jeffries, Hernandez & Valls-Gabaud, Monteiro, Perren, Jørgensen & Lindegren, Gaia/Babusiaux, Bossini and Cantat-Gaudin. The BibTeX came from the DOIs (doi.org).
- **Method:** PARSEC v1.2S details (CMD service, Reimers η = 0.2, Kroupa IMF) replace the placeholder.
- **Acknowledgments:**
  - Tempest acknowledgment, the standard Gaia acknowledgment, and the Harris and BV21 catalogs;
  - software citations for Astropy, NumPy, SciPy, emcee and Matplotlib;
  - **funding is left as a TODO** (you know the grants).
- **GC section:**
  - the comparison figure now shows Δμ against both Harris and BV21, with the outliers marked;
  - numbers refreshed from the final runs;
  - a new subsection, "The outliers", with the tests above and a new ridge-line figure;
  - a summary sentence.
- Compiles with no warnings or undefined citations.

## 5. Follow-up: four other isochrone grids (2026-12-30, afternoon)

Downloaded (with the user's OK) to Tempest `/home/group/davidnidever/chronos/models`: BaSTI-IAC Gaia (E)DR3 isochrones, solar-scaled and [α/Fe]=+0.4 (overshooting, diffusion, η=0.3, Y=0.247); MIST v1.2 UBVRIplus (v/vcrit 0.4); MIST v2.5 UBVRIplus (released 2026-02; [α/Fe]=+0.4, v/vcrit 0.4 used). Converted with `validation/models/convert_models.py` (PARSEC-style labels, Kroupa INT_IMF, which matches PARSEC exactly; BaSTI's interpolated tip-to-ZAHB bridge dropped; Salaris [M/H] for α-enhanced grids; log age 9.0–10.2). `run_gc.py` takes `CHRONOS_GRID`. Fits: `gc/out_{basti_p04,basti_p00,mist12,mist25_p4}` plus `_fixmu` runs; summary in `validation/gc/model_comparison.txt` (made by `compare_models.py`). 45 core-h.

| Grid (G,BP,RP; 28 clusters) | μ − BV21 | scatter | >0.1 mag | median log age | outliers vs other clusters |
|---|---|---|---|---|---|
| PARSEC | +0.031 | 0.069 | 8 | 10.10 | +0.16 |
| BaSTI solar | −0.045 | 0.085 | 9 | 10.14 | +0.20 |
| BaSTI α | −0.057 | 0.095 | 13 | 10.12 | +0.17 |
| MIST v2.5 α | +0.094 | 0.097 | 14 | 10.13 | +0.17 |
| MIST v1.2 | −0.071 | 0.132 | 14 | 10.18 (14 at the 15.8 Gyr edge) | +0.27 |

- PARSEC gives the most consistent distances. The spread of the median offset across grids is 0.17 mag: that is the model systematic.
- The outliers move by up to 0.2 mag between grids (BaSTI α puts NGC 362, 1851, 6715 within 0.04 of BV21; not 288 or 6205), but relative to the other clusters in the same grid they are +0.16 to +0.27 mag farther in every grid. So they are a property of these clusters (e.g. helium-enhanced populations, bluer MS at fixed L) or of their BV21 distances, not of PARSEC.
- Likelihoods are comparable across grids (same stars, same likelihood). Best grid per cluster: PARSEC 7, BaSTI solar 7, MIST v2.5 7, BaSTI α 6, MIST v1.2 1. Metal-poor clusters lean to BaSTI; NGC 6254/6397/6838 to MIST v2.5.
- Possible next tests: BV21's parallax-only distances for the six (done, section 7); isochrones with a helium spread (see section 6).
- Paper: new subsection "Other stellar models", table and figure (fig_gc_models); summary revised; pushed to Overleaf.

## 6. Helium test (2026-12-30, evening)

Downloaded BaSTI-IAC α-enhanced Gaia EDR3 grids with Y = 0.275 and 0.300 (Y = 0.32 exists only near solar metallicity, so it was skipped). Converter fixed to use ages common to all metallicities. All 47 clusters fitted with each, with and without the HB/AGB (`CHRONOS_MAXLABEL=3`). Results: `validation/gc/helium_comparison.txt`, `helium_noHB_comparison.txt`. 47.7 core-h.

| G,BP,RP μ − BV21 | NGC288 | NGC362 | NGC1851 | NGC2808 | NGC6205 | NGC6715 |
|---|---|---|---|---|---|---|
| Y=0.247 | +0.24 | +0.03 | +0.03 | +0.11 | +0.19 | −0.04 |
| Y=0.275 | +0.12 | +0.07 | +0.08 | +0.14 | +0.02 | +1.20 (failed) |
| Y=0.300 | +0.02 | +0.10 | +0.13 | −0.11 | +0.02 | +1.24 (failed) |
| no HB, Y=0.247 / 0.275 / 0.300 | +0.26/+0.25/+0.24 | +0.07/+0.05/+0.05 | +0.09/+0.08/+0.07 | +0.07/+0.08/+0.11 | +0.20/+0.18/+0.16 | +0.05/+0.05/+0.08 |

- With the HB in the model, NGC 288 and 6205 prefer helium-rich grids (ΔlnL 55, 121) and land on BV21. NGC 362, 1851, 2808 prefer Y = 0.247.
- Without the HB, NGC 288 and 6205 stay 0.16–0.26 mag too far for every Y: the gain came from the bluer helium-rich HB matching their blue HBs, not from the main sequence.
- Without the HB, 14 of 28 clusters prefer Y = 0.30 (NGC 6397 by ΔlnL 400), so the main-sequence/RGB preference for helium is general, not specific to the outliers.
- **Conclusion:** a single enhanced Y does not explain the offsets. A helium spread inside each cluster or errors in the BV21 distances remain (section 7 rules out the distances). Paper and summary updated, pushed to Overleaf.

## 7. BV21 distances by method (2026-12-30, night)

BV21 average several independent methods. Their Table 2 (arXiv:2105.09526) gives each one separately; it is now `validation/gc/bv21_methods.txt`. `compare_methods.py` compares the G,BP,RP fits with each method: for each, the median (fit − method) of the other low-reddening clusters is the reference, and the six outliers' excess over it is shown. Results for PARSEC, BaSTI α and MIST v2.5 α: `validation/gc/methods_comparison.txt`. No new fits.

| PARSEC, excess over other clusters (mag) | N outliers | weighted mean excess |
|---|---|---|
| Gaia EDR3 parallax | 3 | +0.11 ± 0.10 |
| Gaia EDR3 kinematic | 4 | +0.21 ± 0.08 |
| HST kinematic | 5 | +0.14 ± 0.03 |
| subdwarf fitting | 5 | +0.10 ± 0.05 |
| HST star counts | 5 | +0.18 ± 0.06 |
| literature mean | 6 | +0.15 ± 0.02 |
| BV21 adopted mean | 6 | +0.16 ± 0.03 |

- The excess appears with every method, including the geometric ones that use no stellar models (parallaxes and kinematic distances). BaSTI α and MIST v2.5 give the same picture (+0.13 to +0.28).
- Parallaxes alone are too noisy to settle it (only 3 of the six have one; NGC 288 +0.50 ± 0.19, NGC 6205 −0.15 ± 0.19), but the HST kinematic distances give +0.14 ± 0.03 on their own.
- **Conclusion:** the BV21 distances are not the cause. The six clusters really are closer than the isochrone fits say, in every grid: their stars are bluer or brighter than single-population models at their metallicity. The six (NGC 288, 362, 1851, 2808, 6205, 6715) are at [Fe/H] −1.15 to −1.58 (Harris) and include known multiple-population clusters (NGC 2808 helium spread, NGC 1851 split SGB, NGC 6715 the Sgr nucleus); a helium spread or other multiple-population effect is the remaining explanation (section 8 rules out a helium spread).

## 8. Night of 2026-12-30/31: helium spread and metallicity

**Two-population fit.** New option `grid2=` (and `metal2_offset=`) in `MagLikelihood` / `magfit.fit` / `chronos.fit`: a second population from its own grid (e.g., helium-enhanced) with the same age, [Fe/H], A_V and distance; its intrinsic fraction `f2` is profiled like the binary fraction. Fit bounds are the age/[M/H] range common to both grids. BaSTI Y=0.30 [M/H] is +0.031 dex above Y=0.247 at the same [Fe/H] (`CHRONOS_DMH2=0.031`). Unit tests added (all 12 pass, including the slow fit). Docs: method.rst "Two populations".

**Synthetic test** (`validation/gc/test_twopop.py`, results `twopop_synth.txt`): 3000 members, Y=0.247/0.300 mixed with f2 = 0, 0.5, 1.
- A full ΔY=0.05 changes the one-population distance by < 0.01 mag (−0.006 with the HB; 0.000 relative to f2=0 without it). It moves log age by +0.04 and [M/H] by −0.03 to −0.07 instead.
- The two-population fit recovers all parameters; f2 is well constrained with the HB (0.65 for 0.5), barely without it (1.00 for 0.5).

**Clusters, two populations** (28 low-reddening, no HB, `twopop_comparison.txt`): the six move by −0.02 to +0.05 mag (288 +0.26→+0.26, 362 +0.07→+0.07, 1851 +0.09→+0.08, 2808 +0.07→+0.12, 6205 +0.20→+0.18, 6715 +0.05→+0.09). Most clusters prefer some Y=0.30 (median f2 0.55; outliers 0.80). Note that the BaSTI no-HB one-population baseline is noisy (scatter 0.21).

**Fixed metallicity** (PARSEC, [M/H] = Harris [Fe/H] + 0.25, `fixmh_comparison.txt`): the free fits put the six 0.25 dex below Harris (others +0.08) and five at the youngest ages (log age 9.96–10.07). With [M/H] fixed: NGC 288 +0.07, 362 +0.03, 6205 +0.12 (2ΔlnL 330–1450 worse), but 1851 +0.22, 2808 +0.29, 6715 fails (−0.68). Overall median +0.030, scatter 0.076.

**Metallicity prior** (new `priors=` option; PARSEC, [M/H] ~ N(Harris [Fe/H] + 0.25, 0.10), `priormh_comparison.txt`): almost no change (outlier excess +0.157 vs +0.161 free; [M/H] − [Fe/H] scatter still 0.27). The prior term is ~10 in lnL against data preferences of hundreds, so the low metallicities are not a weak constraint: they are the fit's response to main sequences bluer than the models.

- **Conclusion:** helium spreads are ruled out as the cause (too small an effect on distance in Gaia bands). The excess goes with low fitted metallicities, which the data strongly prefer; only fixing [M/H] at the literature value removes it, and only for NGC 288, 362 and 6205. NGC 1851, 2808 and 6715 (the most complex populations) stay unexplained. Underlying cause: their main sequences are bluer than every grid at the literature metallicity.
- Paper updated (outlier subsection, abstract, summary, discussion) and pushed to Overleaf; it is now 12 pages.
- Core-hours tonight: about 12 (synthetic 6 tasks, two-pop GC 28, fixed-[M/H] and prior GC 28 each, tests). All 12 unit tests pass, including the slow fit.

## Core-hours tonight
GC test arrays ≈ 8, optimizer GC reruns ≈ 3, synthetic rerun 15.8, ridges and interpolation < 1, tests 0.3, figures < 0.5 → ≈ 29 core-h.
