#!/usr/bin/env python
"""
Compare globular-cluster test runs with Baumgardt & Vasiliev (2021).

Usage: compare_tests.py BASE:DIR [NAME:DIR ...] [--fixmu FREE:FIXED ...]

For each run directory, prints the median offset and robust scatter of the
fitted distance modulus from BV21 (low-reddening clusters, E(B-V)<0.3,
omega Cen excluded) for each band set, and the offsets of the clusters that
were outliers in the baseline.  With --fixmu FREE:FIXED, also prints, per
cluster, 2*Delta lnL between the free fit and the fit with the distance fixed
at BV21 (both on the same stars), and the age and [M/H] of both.
"""
import sys, glob, os
import numpy as np
from astropy.table import Table

OUTLIERS = ['NGC288','NGC362','NGC1851','NGC2808','NGC6205','NGC6715']


def mad(x):
    """
    Robust standard deviation: 1.4826 times the median absolute deviation.

    Parameters
    ----------
    x : array-like
       Values; non-finite values are ignored.

    Returns
    -------
    sigma : float
       Robust scatter (NaN if there are no finite values).
    """
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return 1.4826*np.median(np.abs(x-np.median(x))) if len(x) else np.nan


def bv21_mu(path):
    """
    Distance moduli from the BV21 table.

    Parameters
    ----------
    path : str
       bv21_distances.txt.

    Returns
    -------
    mu : dict
       Distance modulus (mag) keyed by cluster id.
    """
    mu = {}
    for l in open(path):
        if l.startswith('#'):
            continue
        p = l.split()
        mu[p[0]] = 5*np.log10(float(p[3])*1e3)-5
    return mu


def load(d, bandset, mu):
    """
    Read one run's results for one band set.

    Parameters
    ----------
    d : str
       Run directory of <cluster>_<bandset>.fits files.
    bandset : str
       'cmd2' or 'gaia3'.
    mu : dict
       BV21 distance moduli.

    Returns
    -------
    res : dict
       Keyed by cluster: (distmod - mu_BV21, logage, metal, lnlike, nused,
       harris_feh).  Only low-reddening clusters with a BV21 distance.
    """
    res = {}
    for f in glob.glob(os.path.join(d, '*_%s.fits' % bandset)):
        r = Table.read(f)[0]
        cl = str(r['cluster'])
        if r['harris_ebv'] >= 0.3 or cl == 'NGC5139' or cl not in mu:
            continue
        res[cl] = (r['distmod']-mu[cl], r['logage'], r['metal'], r['lnlike'], r['nused'], r['harris_feh'])
    return res


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    mu = bv21_mu(os.path.join(here, 'bv21_distances.txt'))
    args = sys.argv[1:]
    pairs = []
    if '--fixmu' in args:
        k = args.index('--fixmu'); pairs = args[k+1:]; args = args[:k]
    runs = [a.split(':') for a in args]
    for bs in ['gaia3', 'cmd2']:
        print('== %s ==' % bs)
        print('%-10s %3s %7s %6s %5s | ' % ('run', 'N', 'median', 'scat', 'n>.1') + ' '.join('%8s' % o[3:] for o in OUTLIERS))
        for name, d in runs:
            res = load(d, bs, mu)
            if not res:
                continue
            dm = np.array([v[0] for v in res.values()])
            print('%-10s %3d %+7.3f %6.3f %5d | ' % (name, len(dm), np.median(dm), mad(dm), np.sum(np.abs(dm) > 0.1)) +
                  ' '.join('%+8.2f' % res[o][0] if o in res else '%8s' % '-' for o in OUTLIERS))
    for p in pairs:
        free, fixd = p.split(':')
        for bs in ['gaia3']:
            a, b = load(free, bs, mu), load(fixd, bs, mu)
            print('== 2 dlnL (free - fixed at BV21), %s, %s vs %s ==' % (bs, free, fixd))
            rows = sorted(((a[c][0], c) for c in a if c in b))
            for dm, c in rows:
                print('%-8s dmu=%+.2f 2dlnL=%7.1f N=%5d | free logage=%.2f [M/H]=%+.2f | fixed logage=%.2f [M/H]=%+.2f | [Fe/H]=%+.2f' %
                      (c, dm, 2*(a[c][3]-b[c][3]), a[c][4], a[c][1], a[c][2], b[c][1], b[c][2], a[c][5]))
