#!/usr/bin/env python
"""
Compare converted isochrone grids with the PARSEC grid at fixed age.

For each grid file and a few [M/H] values, prints the number of points per
label and the turnoff and RGB-at-M_G=0 colors, next to PARSEC's, as a quick
check that the conversion (labels, magnitudes, IMF) is sensible.

Usage: python check_grid.py GRID1.fits.gz [GRID2.fits.gz ...]
"""
import sys
import numpy as np
from astropy.table import Table


def summary(t, logage, mh):
    """
    Key numbers of the isochrone nearest (logage, mh).

    Parameters
    ----------
    t : astropy.table.Table
       Grid in the Chronos format.
    logage, mh : float
       Wanted log10(age/yr) and [M/H].

    Returns
    -------
    str
       One line: actual [M/H], label counts, turnoff G and BP-RP, BP-RP of the
       RGB at G=0, and the INT_IMF difference between 0.3 and 0.6 Msun.
    """
    la = np.unique(t['LOGAGE']); a = la[np.argmin(np.abs(la-logage))]
    s = t[t['LOGAGE'] == a]
    m = np.unique(s['MH']); m = m[np.argmin(np.abs(m-mh))]
    s = s[s['MH'] == m]
    s = s[np.argsort(s['MINI'], kind='stable')]
    c = s['GAIAEDR3_GBPMAG']-s['GAIAEDR3_GRPMAG']
    g = s['GAIAEDR3_GMAG']
    lab = np.asarray(s['LABEL'])
    ms = np.where(lab == 1)[0]
    ito = ms[np.argmin(c[ms])]
    rgb = np.where(lab == 3)[0]
    crgb = np.interp(0.0, g[rgb][::-1], c[rgb][::-1]) if len(rgb) > 1 else np.nan
    u, n = np.unique(lab, return_counts=True)
    dimf = np.interp(0.6, s['MINI'][ms], s['INT_IMF'][ms])-np.interp(0.3, s['MINI'][ms], s['INT_IMF'][ms])
    return ('age %.3f [M/H] %6.3f labels %s  TO G %.3f BP-RP %.3f  RGB(G=0) %.3f  dIMF %.3f'
            % (a, m, dict(zip(u.tolist(), n.tolist())), g[ito], c[ito], crgb, dimf))


if __name__ == '__main__':
    parsec = Table.read('/home/group/davidnidever/chronos/repo_opt/chronos/data/parsec_grid.fits.gz')
    parsec = parsec[parsec['LABEL'] <= 7]
    grids = {f: Table.read(f) for f in sys.argv[1:]}
    for f, t in grids.items():
        print(f, len(t), 'ages', np.unique(t['LOGAGE'])[[0, -1]], len(np.unique(t['LOGAGE'])),
              'metals', np.unique(t['MH']))
    for mh in [-2.0, -1.5, -1.2, -0.7]:
        print('PARSEC   ', summary(parsec, 10.08, mh))
        for f, t in grids.items():
            print('%-9s' % f.split('_grid')[0][:9], summary(t, 10.08, mh))
