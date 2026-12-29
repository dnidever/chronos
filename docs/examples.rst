********
Examples
********

A Gaia globular cluster
=======================

Fit the three Gaia bands of a proper-motion-selected catalog, using stars
outside the core where BP and RP are not blended, with the catalog's
limits at G = 13.5 and 19.5:

.. code-block:: python

    import numpy as np
    from astropy.table import Table
    import chronos
    from chronos import isochrone

    grid = isochrone.load()
    cat = Table.read('NGC6752_gaiaedr3_pmcut.fits')
    bands = ['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG']
    out, iso = chronos.fit(cat, catnames=bands, isonames=bands, grid=grid,
                           caterrnames=[b+'_ERR' for b in bands],
                           maglim=[19.5, np.inf, np.inf],
                           brightlim=[13.5, -np.inf, -np.inf],
                           figfile='NGC6752_fit.png', verbose=True)
    print(out['age','metal','ext','distmod','distmoderr'])

Holding parameters fixed
========================

.. code-block:: python

    out, iso = chronos.fit(cat, catnames=bands, isonames=bands, grid=grid,
                           fixed={'metal': -1.5, 'av': 0.12})

Binaries, differential reddening and MCMC
=========================================

.. code-block:: python

    out, iso = chronos.fit(cat, catnames=bands, isonames=bands, grid=grid,
                           caterrnames=[b+'_ERR' for b in bands],
                           binaries=True, diffred=True, mcmc=True)
    print(out['fbinary'], out['dav'])

Using the likelihood directly
=============================

:func:`chronos.magfit.fit` returns the likelihood object as well, which can
be evaluated at any parameters or used to get membership probabilities:

.. code-block:: python

    from chronos import magfit
    out, like = magfit.fit(cat, bands, grid, bands,
                           caterrnames=[b+'_ERR' for b in bands])
    best = [out[n][0] for n in ['logage','metal','ext','distmod']]
    lnl = like.lnlike(best)
    pmem = like.membership(best)

Simulated clusters
==================

:func:`chronos.magfit.simulate_cluster` makes a test catalog, with optional
field stars, binaries and differential reddening:

.. code-block:: python

    cat = magfit.simulate_cluster(grid, bands, logage=10.05, metal=-1.2,
                                  av=0.3, distmod=14.0, nstars=1500,
                                  nfield=300, maglim=[20.5, np.inf, np.inf],
                                  binfrac=0.3, seed=1)
