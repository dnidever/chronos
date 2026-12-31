"""
Unit tests for the magnitude-space likelihood and the fitting helpers.

The default tests use small synthetic inputs and run in well under a
second.  Tests marked ``slow`` load the PARSEC grid and fit a simulated
cluster; run them with ``pytest -m slow``.
"""
import numpy as np
import pytest
from astropy.table import Table

from chronos import likelihood as lk
from chronos import magfit


def toy_isochrone(n=200):
    """
    A smooth toy isochrone: a main sequence and a giant branch.

    Parameters
    ----------
    n : int, optional
       Number of points per phase.  Default 200.

    Returns
    -------
    iso : astropy.table.Table
       Columns MINI, INT_IMF, LABEL, A and B (magnitudes).
    """
    m1 = np.linspace(0.2, 0.8, n)
    m2 = np.linspace(0.8, 0.85, n)
    mini = np.concatenate([m1, m2])
    a = np.concatenate([10-8*(m1-0.2), 5.2-40*(m2-0.8)])
    b = a-np.concatenate([1.5-1.2*(m1-0.2), 0.78+6*(m2-0.8)])
    intimf = 1-mini**-1.3                       # any increasing function
    lab = np.concatenate([np.ones(n, int), 3*np.ones(n, int)])
    return Table({'MINI': mini, 'INT_IMF': intimf, 'LABEL': lab, 'A': a, 'B': b})


def bare_likelihood(phot, err, R, knn=32):
    """
    A MagLikelihood with only the attributes _component needs (no grid).

    Parameters
    ----------
    phot, err : numpy.ndarray, shape (N, B)
       Star magnitudes and uncertainties.
    R : numpy.ndarray, shape (B,)
       Extinction coefficients.
    knn : int, optional
       Nearest model points summed per star.  Default 32.

    Returns
    -------
    like : MagLikelihood
       Object usable with _component.
    """
    like = lk.MagLikelihood.__new__(lk.MagLikelihood)
    like.phot, like.err = phot, err
    like.nstars, like.nbands = phot.shape
    like.R, like.knn, like._dav = np.asarray(R, float), knn, 0.0
    like._ivar = 1/err**2
    like._lnnorm = -0.5*np.sum(np.log(2*np.pi*err**2), axis=1)
    return like


def test_photprep_floor_and_mask():
    """Uncertainties get the systematic floor; rows with NaN are dropped."""
    cat = Table({'A': [10.0, np.nan, 12.0], 'B': [9.0, 9.5, 11.0],
                 'AE': [0.0, 0.01, 0.03], 'BE': [0.02, 0.01, 0.0]})
    phot, err, good = lk.photprep(cat, ['A', 'B'], ['AE', 'BE'], sigsys=0.01)
    assert good.tolist() == [True, False, True]
    assert phot.shape == (2, 2)
    np.testing.assert_allclose(err[0], [0.01, np.hypot(0.02, 0.01)])
    with pytest.raises(ValueError):
        lk.photprep(cat, ['A', 'B'], ['AE'])


def test_dense_isochrone_conserves_weight():
    """Dense samples keep the total IMF weight and the step size."""
    iso = toy_isochrone()
    ph, wt, lab, mini = lk.dense_isochrone(iso, ['A', 'B'], dmag=0.02, return_mini=True)
    # the MS (label 1) and giant branch (label 3) are not continuous: two segments
    imf = iso['INT_IMF']
    total = (imf[199]-imf[0])+(imf[399]-imf[200])
    np.testing.assert_allclose(wt.sum(), total, rtol=1e-10)
    step = np.sqrt(np.sum(np.diff(ph[lab == 1], axis=0)**2, axis=1))
    assert step.max() <= 0.02+1e-9
    assert set(np.unique(lab)) == {1, 3}
    assert np.all(np.diff(mini[lab == 1]) > 0)


def test_extcoef_and_background():
    """extcoef keeps the band order; the background is a proper log density."""
    assert lk.extcoef({'A': 1.2, 'B': 0.8}, ['B', 'A']).tolist() == [0.8, 1.2]
    assert lk.extcoef(({'A': 1.0}, None), ['A']).tolist() == [1.0]
    rng = np.random.default_rng(0)
    phot = np.column_stack([rng.uniform(10, 20, 5000), rng.uniform(9, 19, 5000)])
    lnb = lk.background_density(phot, pad=0.0)
    # (m1, m1-m2) spans about 10 x 20 mag; 0.5-99.5 percentile range is a bit less
    assert -np.log(10*20) < lnb < -np.log(9*18)


def test_component_matches_full_covariance():
    """The Sherman-Morrison reddening term equals a brute-force Gaussian."""
    rng = np.random.default_rng(1)
    nb, nm, ns = 3, 40, 25
    R = np.array([1.2, 0.9, 0.6])
    mphot = rng.normal(15, 0.3, (nm, nb))
    w = rng.uniform(0.5, 1.5, nm)
    err = rng.uniform(0.01, 0.05, (ns, nb))
    phot = mphot[rng.integers(0, nm, ns)]+rng.normal(0, 0.05, (ns, nb))
    like = bare_likelihood(phot, err, R, knn=nm)       # all points: exact sum
    for s in [0.0, 0.1, 0.3]:
        like._dav = s
        got = like._component(mphot, w)
        p = w/w.sum()
        want = np.empty(ns)
        for i in range(ns):
            cov = np.diag(err[i]**2)+s**2*np.outer(R, R)
            ic = np.linalg.inv(cov)
            d = phot[i]-mphot
            chi2 = np.einsum('kj,jl,kl->k', d, ic, d)
            lnn = -0.5*(nb*np.log(2*np.pi)+np.linalg.slogdet(cov)[1])
            want[i] = np.log(np.sum(p*np.exp(-0.5*chi2)))+lnn
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-8)


def test_component_empty_weight():
    """A component with no observable weight gives -inf everywhere."""
    like = bare_likelihood(np.zeros((4, 2)), np.ones((4, 2))*0.1, [1.0, 0.5])
    out = like._component(np.zeros((3, 2)), np.zeros(3))
    assert np.all(np.isneginf(out))


def test_maglikelihood_input_checks():
    """MagLikelihood rejects mismatched shapes and empty catalogs."""
    with pytest.raises(ValueError):
        lk.MagLikelihood(np.zeros((5, 2)), np.ones((5, 3)), None, ['A', 'B'], extdict={'A': 1, 'B': 1})
    with pytest.raises(ValueError):
        lk.MagLikelihood(np.zeros((0, 2)), np.ones((0, 2)), None, ['A', 'B'], extdict={'A': 1, 'B': 1})


def test_parse_fixed():
    """Fixed-value keys map to the right parameter indices and units."""
    f = magfit.parse_fixed({'distance': 10.0, 'AV': 0.1, 'age': 1e10, 'feh': -1.0, 'dav': 0.05})
    assert f == pytest.approx({3: 15.0, 2: 0.1, 0: 10.0, 1: -1.0, 4: 0.05})
    assert magfit.parse_fixed(None) == {}
    with pytest.raises(ValueError):
        magfit.parse_fixed({'mass': 1.0})


def test_numerical_hessian_quadratic():
    """The finite-difference Hessian of a quadratic is exact."""
    A = np.array([[2.0, 0.3], [0.3, 1.0]])
    f = lambda x: 0.5*x@A@x
    h = magfit.numerical_hessian(f, np.array([0.1, -0.2]), [1e-3, 1e-3])
    np.testing.assert_allclose(h, A, rtol=1e-5)


@pytest.mark.slow
def test_fit_recovers_simulated_cluster():
    """A simulated Gaia cluster is recovered to within a few sigma."""
    from chronos import isochrone
    grid = isochrone.load()
    names = ['GAIAEDR3_GMAG', 'GAIAEDR3_GBPMAG', 'GAIAEDR3_GRPMAG']
    truth = [10.05, -1.3, 0.3, 14.0]
    cat = magfit.simulate_cluster(grid, names, *truth, nstars=1500, nfield=200, maglim=[19.5, np.inf, np.inf], seed=3)
    out, like = magfit.fit(cat, names, grid, names, caterrnames=[n+'_ERR' for n in names],
                           maglim=[19.5, np.inf, np.inf])
    for p, v in zip(['logage', 'metal', 'ext', 'distmod'], truth):
        assert abs(out[p][0]-v) < max(5*out[p+'err'][0], 0.02), p


def test_twopop_rejects_binaries():
    """A second population cannot be combined with the binary model."""
    with pytest.raises(ValueError):
        lk.MagLikelihood(np.zeros((5, 2)), np.ones((5, 2))*0.1, None, ['A', 'B'],
                         extdict={'A': 1, 'B': 1}, binaries=True, grid2=object())


def test_twopop_fraction_recovered():
    """
    The profiled second-population fraction matches the input.

    Two toy populations differ by 0.08 mag in one band (like a bluer,
    helium-rich main sequence); 30% of the stars come from the second.
    The fraction found by profile_fc_fb, with the cluster fraction set by
    EM inside it, should be close to 0.3.
    """
    rng = np.random.default_rng(5)
    iso = toy_isochrone()
    iso = iso[iso['LABEL'] == 1]                   # main sequence only
    dphot, dwt, dlab = lk.dense_isochrone(iso, ['A', 'B'], dmag=0.005)
    dphot2 = dphot.copy()
    dphot2[:, 1] += 0.08
    n, f2 = 4000, 0.3
    p = dwt/dwt.sum()
    i1 = rng.choice(len(dphot), int(n*(1-f2)), p=p)
    i2 = rng.choice(len(dphot), int(n*f2), p=p)
    err = np.full((n, 2), 0.01)
    phot = np.vstack([dphot[i1], dphot2[i2]]) + rng.normal(0, 0.01, (n, 2))
    like = bare_likelihood(phot, err, [1.0, 0.5], knn=64)
    like._lns = like._component(dphot, dwt, dwt.sum())
    like._lnb = like._component(dphot2, dwt, dwt.sum())
    like._As = like._Ab = 1.0
    like.lnbg = -10.0                              # negligible field
    fc, fb = like.profile_fc_fb()
    assert abs(fb-f2) < 0.05
    assert fc > 0.99


def test_parse_priors_units():
    """Priors map to internal indices; kpc and years convert to first order."""
    pri = magfit.parse_priors({'metal': (-1.2, 0.1), 'distance': (10.0, 0.1), 'age': (1e10, 1e9)})
    assert pri[1] == pytest.approx((-1.2, 0.1))
    assert pri[3][0] == pytest.approx(15.0)
    assert pri[3][1] == pytest.approx(5/np.log(10)*0.01)
    assert pri[0] == pytest.approx((10.0, 0.1/np.log(10)))
    assert magfit.lnprior(np.array([10.0, -1.0, 0, 15.0, 0]), {1: (-1.2, 0.1)}) == pytest.approx(-2.0)
    assert magfit.parse_priors(None) == {}
    with pytest.raises(ValueError):
        magfit.parse_priors({'metal': (-1.2, 0.0)})
