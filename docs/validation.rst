**********
Validation
**********

The scripts in ``validation/`` test the method on simulated clusters and on
Gaia EDR3 photometry of Galactic globular clusters.  The numbers below are
from those runs (December 2026); the details are in the accompanying paper.

Simulated clusters
==================

100 random clusters per case (log age 9.6--10.15, [M/H] −2.1 to +0.2,
:math:`A_V` 0--1, 1500 members and 300 field stars), fitted with one CMD
(G, G\ :sub:`RP`), the three Gaia bands, and Gaia plus 2MASS J, K\ :sub:`s`
on the same stars.

======================  ===========  ==========  ===========  ============
Robust scatter          log age      [M/H]       :math:`A_V`  distance mod.
======================  ===========  ==========  ===========  ============
one CMD                 0.0032       0.0093      0.0065       0.0043
Gaia 3 bands            0.0016       0.0037      0.0026       0.0017
Gaia + 2MASS            0.0006       0.0016      0.0009       0.0006
======================  ===========  ==========  ===========  ============

There is no bias, and the Hessian uncertainties match the scatter.  These
are statistical errors; differences between stellar models are much larger
(clusters made with MIST and fitted with PARSEC come out 0.05 dex younger
and 0.07 mag more distant).

Globular clusters
=================

For 28 low-reddening clusters (Gaia EDR3, stars outside one half-light
radius, 13.5 ≤ G ≤ 19.5), the three-band distance moduli agree with
Baumgardt & Vasiliev (2021) to +0.03 mag with a scatter of 0.07 mag; with
one CMD the offset is +0.14 mag.  Metallicities from the three broad Gaia
bands are weak (0.3 dex scatter against Harris 2010), and reddened bulge
clusters are not yet fitted well.

Six clusters (NGC 288, 362, 1851, 2808, 6205 and 6715) come out 0.14-0.22 mag
too distant.  Blending of the BP/RP photometry, the faint limit, binaries,
the optimizer and the isochrone interpolation were all tested and ruled out.
Refitting all clusters with four other grids (BaSTI-IAC solar-scaled and
alpha-enhanced, MIST v1.2 and the alpha-enhanced MIST v2.5) shows that these
six stay 0.16-0.27 mag farther than the other clusters with every grid, so
the offset belongs to these clusters rather than to PARSEC.  It is not in the
reference distances either: compared with each of Baumgardt & Vasiliev's
methods separately, including the geometric Gaia parallax and kinematic
distances, the six show the same excess (HST kinematic distances alone give
+0.14 +/- 0.03 mag; ``validation/gc/compare_methods.py``).  Helium-enhanced
BaSTI grids (Y = 0.275, 0.30) do not remove the offsets: they only help
NGC 288 and 6205 through their bluer horizontal branches.  Nor does a helium
spread: a two-population fit (``grid2=``) moves the six by at most 0.05 mag,
and in simulations a helium difference of 0.05 changes the distance by less
than 0.01 mag.  The offsets go with low fitted metallicities; fixing [M/H]
at the Harris [Fe/H] + 0.25 removes them for NGC 288, 362 and 6205, but not
for NGC 1851, 2808 and 6715.  PARSEC gives the most consistent distances of the five
grids (+0.03 +/- 0.07 mag from Baumgardt & Vasiliev); the median offsets of
the grids span 0.17 mag.  ``validation/models/convert_models.py`` converts
BaSTI and MIST isochrones to the Chronos grid format, and
``validation/OVERNIGHT_2026-12-30.md`` has the details.
