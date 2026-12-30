#!/usr/bin/env python
"""
Compare globular-cluster fits made with different isochrone grids.

Usage::

    compare_models.py OUTFIG NAME:FREEDIR[:FIXDIR] [NAME:FREEDIR[:FIXDIR] ...]

For each model grid (one run directory of free fits, and optionally one with
the distance fixed at Baumgardt & Vasiliev 2021), prints for both band sets:

* the median offset and robust scatter of the fitted distance modulus from
  BV21, and how many clusters are off by more than 0.1 mag;
* the median log age and how many fits sit at the top of the age grid;
* the median and scatter of [M/H] minus the Harris [Fe/H];
* the median G,BP,RP minus G,RP distance difference;
* the summed 2 Delta lnL between the free fit and the fit at the BV21
  distance (how strongly the data reject the BV21 distance for that model).

Because every grid is fitted to the same stars with the same likelihood, the
log likelihoods of different grids can be compared directly; the script also
counts, per cluster, which grid fits best (gaia3).

Only low-reddening clusters (Harris E(B-V) < 0.3) with a BV21 distance are
used, and omega Cen is left out, as in compare_tests.py.  OUTFIG gets a
figure of the gaia3 distance offsets against [Fe/H], one panel per grid.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_tests import mad, bv21_mu, load, OUTLIERS


def summarize(name, free, fixd, bs, agemax):
    """
    Print one line of summary numbers for one grid and band set.

    Parameters
    ----------
    name : str
       Grid label.
    free, fixd : dict
       Results of :func:`compare_tests.load` for the free and fixed-distance
       runs (``fixd`` may be empty).
    bs : str
       Band set name.
    agemax : float
       Top of the grid in log age; fits within 0.01 dex count as at the edge.
    """
    dm = np.array([v[0] for v in free.values()])
    la = np.array([v[1] for v in free.values()])
    dz = np.array([v[2]-v[5] for v in free.values()])
    s2 = [2*(free[c][3]-fixd[c][3]) for c in free if c in fixd]
    print('%-10s %-5s %3d %+7.3f %6.3f %4d | %6.3f %3d | %+6.2f %5.2f | %8.0f' %
          (name, bs, len(dm), np.median(dm), mad(dm), np.sum(np.abs(dm) > 0.1),
           np.median(la), np.sum(la > agemax-0.01), np.median(dz), mad(dz),
           np.sum(s2) if s2 else np.nan))


def main(argv):
    """
    Command-line entry point.

    Parameters
    ----------
    argv : list of str
       OUTFIG followed by NAME:FREEDIR[:FIXDIR] specifications.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    mu = bv21_mu(os.path.join(here, 'bv21_distances.txt'))
    outfig = argv[0]
    specs = [a.split(':') for a in argv[1:]]
    runs = {}
    for sp in specs:
        name, fr = sp[0], sp[1]
        fx = sp[2] if len(sp) > 2 else None
        runs[name] = {bs: (load(fr, bs, mu), load(fx, bs, mu) if fx else {}) for bs in ['gaia3', 'cmd2']}

    print('%-10s %-5s %3s %7s %6s %4s | %6s %3s | %6s %5s | %8s' %
          ('grid', 'bands', 'N', 'dmu', 'scat', '>.1', 'logage', 'edg', 'dZ', 'scat', 'sum2dlnL'))
    for name, r in runs.items():
        for bs in ['gaia3', 'cmd2']:
            if r[bs][0]:
                summarize(name, r[bs][0], r[bs][1], bs, 10.2)
    # band-set consistency
    print('\nmedian distmod(gaia3) - distmod(cmd2):')
    for name, r in runs.items():
        g, c = r['gaia3'][0], r['cmd2'][0]
        d = [g[k][0]-c[k][0] for k in g if k in c]
        print('  %-10s %+.3f (scatter %.3f, N=%d)' % (name, np.median(d), mad(d), len(d)))
    # outliers
    print('\ngaia3 distmod - BV21 for the PARSEC outliers:')
    print('  %-10s ' % '' + ' '.join('%8s' % o for o in OUTLIERS))
    for name, r in runs.items():
        g = r['gaia3'][0]
        print('  %-10s ' % name + ' '.join('%+8.2f' % g[o][0] if o in g else '%8s' % '-' for o in OUTLIERS))
    # the same, relative to the median of the other clusters in that grid
    print('\nrelative to the median of the non-outliers in the same grid:')
    for name, r in runs.items():
        g = r['gaia3'][0]
        ref = np.median([g[c][0] for c in g if c not in OUTLIERS])
        rel = [g[o][0]-ref for o in OUTLIERS if o in g]
        print('  %-10s ' % name + ' '.join('%+8.2f' % (g[o][0]-ref) if o in g else '%8s' % '-' for o in OUTLIERS)
              + '   mean %+.2f' % np.mean(rel))
    # best grid per cluster (same stars, same likelihood -> lnL comparable)
    names = list(runs)
    common = set.intersection(*[set(runs[n]['gaia3'][0]) for n in names])
    best = {n: 0 for n in names}
    print('\nper cluster lnL relative to the best grid (gaia3, %d clusters in all grids):' % len(common))
    print('  %-8s ' % 'cluster' + ' '.join('%9s' % n for n in names))
    for c in sorted(common, key=lambda c: runs[names[0]]['gaia3'][0][c][5]):
        ll = np.array([runs[n]['gaia3'][0][c][3] for n in names])
        best[names[int(np.argmax(ll))]] += 1
        print('  %-8s ' % c + ' '.join('%9.1f' % v for v in ll-ll.max()))
    print('  best grid counts:', best)

    # figure: gaia3 offsets vs [Fe/H]
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(3.0*n, 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        g = runs[name]['gaia3'][0]
        cl = list(g)
        feh = np.array([g[c][5] for c in cl])
        dm = np.array([g[c][0] for c in cl])
        out = np.array([c in OUTLIERS for c in cl])
        ax.axhline(0, color='0.5', lw=0.8)
        ax.scatter(feh[~out], dm[~out], s=14, c='k')
        ax.scatter(feh[out], dm[out], s=30, marker='x', c='C3', label='PARSEC outliers')
        ax.set_title('%s: %+.3f, $\\sigma$=%.3f' % (name.replace('_', ' '), np.median(dm), mad(dm)), fontsize=9)
        ax.set_xlabel('[Fe/H] (Harris)')
    axes[0].set_ylabel(r'$\mu_{\rm fit}-\mu_{\rm BV21}$ (G, BP, RP)')
    axes[0].legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    fig.savefig(outfig)
    fig.savefig(os.path.splitext(outfig)[0]+'.png', dpi=150)
    print('wrote', outfig)


if __name__ == '__main__':
    main(sys.argv[1:])
