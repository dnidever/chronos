=========
Changelog
=========

1.1.0 (unreleased)
==================

The fit was rewritten.  ``chronos.fit(method='mag')`` (now the default) fits
all bands at once with a likelihood in magnitude space; the original
nearest-point method is still available as ``method='nearest'``.

New
---

- ``chronos.likelihood.MagLikelihood``: a densely sampled, IMF-weighted
  isochrone in N-band magnitude space, per-band Gaussian errors with a
  systematic floor, soft faint and bright selection limits, and a uniform
  field-star term.  The cluster fraction is found by EM at each step.
- Optional unresolved-binary model (``binaries=True``): a flat mass-ratio
  distribution from q = 0.1 to 1, with the intrinsic binary fraction fitted.
- Optional differential reddening (``diffred=True``): a Gaussian spread in
  A_V, added to each star's covariance as a rank-one term along the
  reddening vector (Sherman-Morrison, no extra cost per star).
- ``chronos.magfit.fit``: two coarse scans (nearest-neighbor and likelihood),
  multi-start Nelder-Mead, uncertainties from the Hessian or from emcee.
  Any parameter can be fixed (``fixed={'distmod': 14.5}`` and so on).
- Optional second stellar population (``grid2=...``, with
  ``metal2_offset``): e.g., helium-enhanced isochrones with the same age,
  metallicity, extinction and distance, with the intrinsic fraction of the
  second population fitted (output column ``f2``).
- Gaussian priors on any parameter (``priors={'metal': (-1.2, 0.1)}``),
  used in the optimization, the Hessian and emcee.
- ``chronos.magfit.simulate_cluster`` for tests (IMF sampling, binaries,
  field stars, differential reddening).
- ``chronos.isochrone.FastInterp``: precomputed isochrone interpolation,
  about 0.4 ms per isochrone instead of 0.1 s.  ``IsoGrid(...)`` uses it by
  default.
- ``chronos.fit`` is available at the package top level, and passes extra
  keyword arguments to ``magfit.fit``.
- Unit tests in ``tests/`` (``pytest``; ``pytest -m slow`` also fits a
  simulated cluster with the real grid).
- Validation suites in ``validation/`` (simulated clusters, model mismatch,
  Gaia EDR3 globular clusters), and ``validation/models/convert_models.py``
  to convert BaSTI-IAC and MIST isochrones to the Chronos grid format.
- New documentation and logo.

Fixed
-----

- Fixing the distance modulus crashed (``fixpars`` index error).
- A fixed metallicity was ignored in the grid search (``metal`` vs
  ``metals``), and a typo compared the metallicity with the ages.
- Exact grid nodes kept the evolutionary labels 8 and 9, which interpolated
  isochrones dropped, so the likelihood jumped at the nodes.
- The Hessian errors used the wrong step and ``1/diag`` instead of the
  inverse matrix.
- The MCMC used ``np.int`` (removed in numpy 1.24) and ran far too few
  steps.
- Ages are fitted in log age, with interpolation in log age.
- The optimizer settles on grid edges correctly (bounded parameters get a
  smooth penalty instead of an invalid value), and polishes the two best
  starting solutions.
- ``MagLikelihood`` raises a clear error for empty or mismatched input.
- Read the Docs build: ``corner`` added to the docs requirements.
- Packaging: all metadata now lives in ``setup.cfg`` (PyPI name
  ``thechronos``), with a ``pyproject.toml`` build backend.  The missing
  runtime dependencies (``matplotlib``, and ``pandas`` and ``dill`` needed by
  ``dlnpyutils``) are declared, ``scipy`` is capped below 1.18 (``dlnpyutils``
  fails to import with it), and the unused old PARSEC grid (18 MB) is left out
  of the distribution.
