**********
The method
**********

The likelihood
==============

For each trial (age, metallicity, :math:`A_V`, distance modulus) the
isochrone is resampled every 0.02 mag along its length in all bands.  Each
sample carries the number of stars expected there from the initial mass
function.  The samples are reddened, shifted to the distance and multiplied
by the selection function (smooth faint and bright limits, 0.05 mag wide),
so they describe the observed distribution of members in magnitude space.

The probability of star *i* under the cluster model is the sum, over the
model samples, of the sample weight times a Gaussian in all *N* bands with
the star's own uncertainties plus a systematic floor (``sigsys``, 0.01 mag by
default).  Only the 64 nearest samples contribute.  Field stars are a
uniform density in (first band, colors), and the cluster fraction is found
by expectation--maximization at every step.  The log likelihood is the sum
over stars of :math:`\ln[f_c\,p_{\rm cl} + (1-f_c)\,p_{\rm field}]`.

This differs from the original |Chronos| method (``method='nearest'``),
which used the distance from each star to the nearest isochrone point.  That
ignores how many stars each part of the isochrone should hold, depends on
how finely the isochrone is sampled, and cannot tell members from field
stars.

Unresolved binaries
===================

With ``binaries=True`` each main-sequence point gets companions with mass
ratios uniform between 0.1 and 1, whose light is added to the primary.  The
binary fraction ``fbinary`` is fitted.  It is the intrinsic fraction: the
single and binary sequences are each normalized to the full population, so
selection effects are accounted for.  On simulated clusters with 30%
binaries, ignoring them makes distances too short by 0.01--0.02 mag; the
binary model removes most of that.

Differential reddening
======================

With ``diffred=True`` each star's extinction is drawn from a Gaussian of
width :math:`\sigma(A_V)`, returned as the column ``dav``.  This adds a
rank-one term along the reddening vector to each star's covariance, which is
inverted in closed form, so the fit is no slower.  Use it with three or more
bands: with a single color it absorbs the intrinsic width of the sequences.

Optimization and uncertainties
==============================

Two coarse scans over age, metallicity, :math:`A_V` and distance pick the
starting points: a fast nearest-neighbour score, and the likelihood itself
on a subsample of 1000 stars with errors inflated by 0.05 mag (which finds
the right basin when the first score does not).  The best cells of both are
refined with Nelder--Mead (``nstart`` of them, 6 by default), and the best
result is refined twice more.  Uncertainties come from the numerical
Hessian, or from ``emcee`` with ``mcmc=True``.

Options
=======

These keywords of :func:`chronos.magfit.fit` can also be passed to
:func:`chronos.fit`:

=================  ========================================================
``sigsys``         systematic floor added to every band (default 0.01 mag)
``maglim``         faint limit per band
``brightlim``      bright limit per band
``fixed``          fixed parameters, e.g. ``{'distmod': 14.4, 'av': 0.1}``
``binaries``       fit unresolved binaries (default False)
``diffred``        fit differential reddening (default False)
``maxlabel``       last evolutionary phase in the model: 7 (through the
                   early AGB, default) or 3 (no horizontal branch)
``nstart``         number of starting points refined (default 6)
``mcmc``           emcee uncertainties (default False)
``logages``,       coarse-scan grids
``metals``,
``avs``, ``mus``
=================  ========================================================
