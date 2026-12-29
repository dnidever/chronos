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
