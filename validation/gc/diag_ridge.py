#!/usr/bin/env python
"""
Ridge-line residuals of globular-cluster fits: where in the CMD does the
model miss the data?

Usage: diag_ridge.py CATDIR FREEDIR FIXEDDIR OUTFILE CLUSTER [CLUSTER ...]

For each cluster, the stars are selected as in run_gc.py (outside one rh,
13.5<=G<=19.5, at most 8000).  For the free fit and the fit with the
distance fixed at BV21 (gaia3 results), stars with membership probability
>0.5 are binned in absolute magnitude M_G = G - mu - A_G (0.25 mag bins).
In each bin the median observed G-RP and BP-RP colors are compared with the
model's (single stars, labels 1-3, IMF-weighted median color of the model
points in the bin, after the selection function).  Writes one row per
cluster, fit and bin to OUTFILE (FITS).
"""
import os, sys
import numpy as np
from astropy.table import Table
from chronos import isochrone, likelihood as lk

BANDS = ['GAIAEDR3_GMAG', 'GAIAEDR3_GBPMAG', 'GAIAEDR3_GRPMAG']
GMIN, GMAX, NMAX = 13.5, 19.5, 8000


def select(cat, h):
    """
    Select stars as in run_gc.py (baseline options).

    Parameters
    ----------
    cat : astropy.table.Table
       PM-cut Gaia EDR3 catalog of one cluster.
    h : astropy.table.Row
       Harris (2010) row of the cluster (RA in hours, DEC, RH in arcmin).

    Returns
    -------
    phot, err : numpy.ndarray, shape (N, 3)
       G, BP, RP magnitudes and uncertainties (with the 0.01 mag floor).
    """
    ra0, dec0 = h['RA']*15.0, h['DEC']
    rh = h['RH'] if h['RH'] < 1e5 else 1.0
    r = 60*np.hypot((np.asarray(cat['RA'])-ra0)*np.cos(np.deg2rad(dec0)), np.asarray(cat['DEC'])-dec0)
    g = np.asarray(cat['GMAG'], float)
    ok = np.isfinite(g) & np.isfinite(np.asarray(cat['BP'], float)) & np.isfinite(np.asarray(cat['RP'], float))
    for e in ['GERR', 'BPERR', 'RPERR']:
        ok &= np.isfinite(np.asarray(cat[e], float)) & (np.asarray(cat[e], float) > 0)
    ok &= (g >= GMIN) & (g <= GMAX) & (r >= rh)
    sub = cat[ok]
    rng = np.random.default_rng(1)
    if len(sub) > NMAX:
        sub = sub[np.sort(rng.choice(len(sub), NMAX, replace=False))]
    data = Table()
    for c, i in zip(['GMAG', 'BP', 'RP'], BANDS):
        data[i] = sub[c]
    for c, i in zip(['GERR', 'BPERR', 'RPERR'], BANDS):
        data[i+'_ERR'] = sub[c]
    phot, err, good = lk.photprep(data, BANDS, [b+'_ERR' for b in BANDS], sigsys=0.01)
    return phot, err


def ridge(like, pars, fc, edges):
    """
    Observed and model ridge lines in absolute G.

    Parameters
    ----------
    like : MagLikelihood
       Likelihood for the cluster's stars.
    pars : list
       [logage, metal, A_V, distmod].
    fc : float
       Cluster fraction of the fit.
    edges : numpy.ndarray
       Bin edges in M_G.

    Returns
    -------
    rows : list of tuple
       (M_G bin center, N members, observed G-RP, model G-RP, observed
       BP-RP, model BP-RP) for bins with at least 10 members and model
       points.
    """
    pm = like.membership(pars, fc=fc)
    shift = pars[3]+pars[2]*like.R
    mph, w, lab = like.model(pars)
    keep = lab <= 3
    mabs = mph[keep]-shift
    wm = w[keep]
    dabs = like.phot-shift
    mem = pm > 0.5
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sd = mem & (dabs[:, 0] >= lo) & (dabs[:, 0] < hi)
        sm = (mabs[:, 0] >= lo) & (mabs[:, 0] < hi) & (wm > 0)
        if sd.sum() < 10 or sm.sum() < 1:
            continue
        def wmed(x, ww):
            """Weighted median of x."""
            o = np.argsort(x); c = np.cumsum(ww[o]); return x[o][np.searchsorted(c, 0.5*c[-1])]
        mgr = wmed(mabs[sm, 0]-mabs[sm, 2], wm[sm])
        mbr = wmed(mabs[sm, 1]-mabs[sm, 2], wm[sm])
        # observed: median color of members near the model sequence (drops HB/AGB/blends)
        gr = dabs[sd, 0]-dabs[sd, 2]; br = dabs[sd, 1]-dabs[sd, 2]
        near = np.abs(gr-mgr) < 0.15
        if near.sum() < 10:
            continue
        out.append((0.5*(lo+hi), int(near.sum()), np.median(gr[near]), mgr, np.median(br[near]), mbr))
    return out


if __name__ == '__main__':
    catdir, freedir, fixdir, outfile = sys.argv[1:5]
    clusters = sys.argv[5:]
    here = os.path.dirname(os.path.abspath(__file__))
    harris = Table.read(os.path.join(here, 'harris_mwgc.fits'), 1)
    hid = np.char.upper(np.char.replace(np.char.strip(np.asarray(harris['ID']).astype(str)), ' ', '')).astype(str)
    grid = isochrone.load()
    edges = np.arange(-3.0, 6.01, 0.25)
    rows = []
    for cl in clusters:
        try:
            cat = Table.read(os.path.join(catdir, cl+'_gaiaedr3_pmcut.fits'))
            phot, err = select(cat, harris[hid == cl][0])
            like = lk.MagLikelihood(phot, err, grid, BANDS, maglim=[GMAX, np.inf, np.inf],
                                    brightlim=[GMIN, -np.inf, -np.inf])
            for kind, d in [('free', freedir), ('fixed', fixdir)]:
                f = os.path.join(d, cl+'_gaia3.fits')
                if not os.path.exists(f):
                    continue
                r = Table.read(f)[0]
                pars = [r['logage'], r['metal'], r['ext'], r['distmod']]
                for b in ridge(like, pars, r['fcluster'], edges):
                    rows.append((cl, kind)+tuple(pars)+b)
            print(cl, 'done', flush=True)
        except Exception as e:
            print(cl, 'failed:', e, flush=True)
    t = Table(rows=rows, names=['cluster', 'fit', 'logage', 'metal', 'ext', 'distmod', 'mg', 'n',
                                'gr_obs', 'gr_mod', 'br_obs', 'br_mod'])
    t.write(outfile, overwrite=True)
