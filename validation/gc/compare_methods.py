#!/usr/bin/env python
"""
Compare Chronos GC distances with BV21's distances from each separate method.

Usage: compare_methods.py NAME:DIR [NAME:DIR ...]

Baumgardt & Vasiliev (2021) average several independent distance methods
(Gaia EDR3 parallaxes, Gaia and HST kinematic distances, subdwarf fitting,
HST star counts, and a literature mean that is mostly CMD and RR Lyrae work).
The six clusters that Chronos puts 0.14-0.22 mag beyond the BV21 mean
(``compare_tests.OUTLIERS``) might be explained by one method pulling the BV21
mean too close.  For every run directory and method this script prints

* the median and robust scatter of (Chronos - method) for the other
  low-reddening clusters, and
* each outlier's (Chronos - method) relative to that median, with the method
  error in magnitudes, plus the error-weighted mean excess of the outliers.

If the outliers' excess vanishes for some methods, the BV21 mean is the
problem; if it stays at about +0.16 mag for every method, the distances are
fine and the excess comes from the fits (or the clusters).

The method table, ``bv21_methods.txt``, is BV21's Table 2 (arXiv:2105.09526).
"""
import sys, os
import numpy as np
from compare_tests import mad, bv21_mu, load, OUTLIERS

METHODS = ['par', 'gkin', 'hkin', 'subdw', 'starcnt', 'lit', 'mean']
LABELS = {'par': 'Gaia EDR3 parallax', 'gkin': 'Gaia EDR3 kinematic',
          'hkin': 'HST kinematic', 'subdw': 'subdwarf fitting',
          'starcnt': 'HST star counts', 'lit': 'literature mean',
          'mean': 'BV21 adopted mean'}


def read_methods(path):
    """
    Read BV21's per-method distance table.

    Parameters
    ----------
    path : str
       bv21_methods.txt (id, then distance and error in kpc for each method
       in ``METHODS``, then the number of determinations).

    Returns
    -------
    tab : dict
       tab[cluster][method] = (mu, mu_err) in magnitudes; NaN where the
       method gives no distance.  The error is 5/ln10 * sigma_D / D.
    """
    tab = {}
    for l in open(path):
        if l.startswith('#'):
            continue
        p = l.split()
        v = np.array(p[1:1+2*len(METHODS)], float).reshape(-1, 2)
        tab[p[0]] = {m: (5*np.log10(d*1e3)-5, 5/np.log(10)*e/d)
                     for m, (d, e) in zip(METHODS, v)}
    return tab


def compare(res, mu_mean, tab, method):
    """
    Offsets of the Chronos distances from one BV21 method.

    Parameters
    ----------
    res : dict
       Output of ``compare_tests.load`` (first element = Chronos - BV21 mean).
    mu_mean : dict
       BV21 mean distance moduli used by ``load``.
    tab : dict
       Output of ``read_methods``.
    method : str
       One of ``METHODS``.

    Returns
    -------
    ref_med : float
       Median (Chronos - method) of the non-outlier clusters (mag).
    ref_scat : float
       Robust scatter of the same (mag).
    nref : int
       Number of non-outlier clusters with this method.
    out : dict
       out[cluster] = (excess, method error) for the outliers that have this
       method; excess = (Chronos - method) - ref_med.
    """
    dd = {}
    for c, v in res.items():
        m, e = tab.get(c, {}).get(method, (np.nan, np.nan))
        if np.isfinite(m):
            dd[c] = (v[0] + mu_mean[c] - m, e)
    ref = np.array([dd[c][0] for c in dd if c not in OUTLIERS])
    med = np.median(ref) if len(ref) else np.nan
    out = {c: (dd[c][0]-med, dd[c][1]) for c in OUTLIERS if c in dd}
    return med, mad(ref), len(ref), out


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    mu = bv21_mu(os.path.join(here, 'bv21_distances.txt'))
    tab = read_methods(os.path.join(here, 'bv21_methods.txt'))
    for name, d in (a.split(':') for a in sys.argv[1:]):
        res = load(d, 'gaia3', mu)
        print('== %s (gaia3, %d low-reddening clusters) ==' % (name, len(res)))
        print('%-20s %4s %7s %6s | ' % ('method', 'Nref', 'median', 'scat') +
              ' '.join('%13s' % o for o in OUTLIERS) + ' | wmean excess')
        for m in METHODS:
            med, scat, n, out = compare(res, mu, tab, m)
            cells = ['%+6.2f(%4.2f)' % out[o] if o in out else '%13s' % '-' for o in OUTLIERS]
            if out:
                x = np.array([v[0] for v in out.values()]); e = np.array([v[1] for v in out.values()])
                w = 1/(e**2 + scat**2)   # method error plus the cluster-to-cluster scatter
                wm = '%+.3f +- %.3f (N=%d)' % (np.sum(w*x)/np.sum(w), 1/np.sqrt(np.sum(w)), len(x))
            else:
                wm = '-'
            print('%-20s %4d %+7.3f %6.3f | ' % (LABELS[m], n, med, scat) + ' '.join(cells) + ' | ' + wm)
        print()
