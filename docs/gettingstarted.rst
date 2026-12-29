***************
Getting Started
***************

The isochrone grid
==================

Isochrones are held in an :class:`~chronos.isochrone.IsoGrid`, a grid in
age and metallicity.  Load the default PARSEC grid with

    >>> from chronos import isochrone
    >>> grid = isochrone.load()
    >>> grid.minage, grid.maxage, grid.minmetal, grid.maxmetal

Calling the grid returns an isochrone at any age (in years) and
metallicity, optionally reddened and shifted to a distance modulus:

    >>> iso = grid(12e9, -1.5, ext=0.3, distmod=14.5,
    ...            names=['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG'])

Isochrones between grid nodes are interpolated.  By default this uses a
precomputed interpolator (:class:`~chronos.isochrone.FastInterp`): each
evolutionary phase of every grid isochrone is resampled once onto common
points, so an interpolated isochrone is a weighted average of four arrays
(about 0.4 ms instead of 0.1 s).  Pass ``fast=False`` for the original
interpolation.

The grid's photometric columns are named like ``GAIAEDR3_GMAG``,
``TMASS_KSMAG``, ``DECAM_GMAG`` or ``SDSS_RMAG``.  Extinction coefficients
:math:`A_\lambda/A_V` for these columns are in ``chronos/data/extinctions.txt``.


Fitting a cluster
=================

The catalog is an astropy Table with one column per band and, ideally, one
uncertainty column per band:

    >>> from astropy.table import Table
    >>> import chronos
    >>> cat = Table.read('NGC104_gaiaedr3_pmcut.fits')
    >>> bands = ['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG']
    >>> out, bestiso = chronos.fit(cat, catnames=bands, isonames=bands, grid=grid,
    ...                            caterrnames=[b+'_ERR' for b in bands],
    ...                            maglim=[19.5, 99, 99], verbose=True)
    >>> out['age','metal','ext','distmod','distmoderr','fcluster']

``out`` is a one-row table with the best values and their uncertainties
(``logage``, ``metal``, ``ext`` = :math:`A_V`, ``distmod``, each with an
``err`` column), the age in years and distance in kpc, the cluster fraction
``fcluster``, the number of members, and the log likelihood.  ``bestiso`` is
the best-fitting isochrone.

The catalog should contain the stars you would like fitted, members and
field stars together; |Chronos| fits the fraction of members.  Tell it where
the catalog is cut: ``maglim`` is the faint limit in each band, and the
optional ``brightlim`` the bright limit (use a large or negative value for
bands that are not cut).  Without ``maglim`` the faintest star in each band
is used.
