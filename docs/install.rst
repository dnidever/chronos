************
Installation
************

Installing Chronos
==================

Install it from source from GitHub:

.. code-block:: bash

    pip install git+https://github.com/dnidever/chronos

or from a clone:

.. code-block:: bash

    git clone https://github.com/dnidever/chronos
    cd chronos
    pip install -e .

The package includes a PARSEC isochrone grid (``chronos/data/parsec_grid.fits.gz``)
with Johnson, Gaia EDR3, SDSS, 2MASS, Washington and DECam magnitudes.


Dependencies
============

- numpy
- scipy
- astropy
- matplotlib
- emcee (for MCMC uncertainties)
- `dlnpyutils <https://github.com/dnidever/dlnpyutils>`_.  Its current PyPI
  release imports ``pandas`` and ``dill`` without declaring them, so install
  those too.

Running the tests
=================

The unit tests use ``pytest``::

    pytest            # fast tests (about a second after import)
    pytest -m slow    # also fits a simulated cluster with the real grid (minutes)
