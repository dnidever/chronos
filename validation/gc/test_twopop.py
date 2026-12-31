#!/usr/bin/env python
"""
Synthetic test of the two-population (helium-spread) fit.

Usage: test_twopop.py GRID1 GRID2 OUTFILE [F2] [MAXLABEL] [SEED] [DMH2]

Simulates a cluster whose members are a mix of two populations with the
same age, [M/H], A_V and distance: a fraction (1 - F2) from GRID1 (e.g.,
Y = 0.247) and F2 from GRID2 (e.g., Y = 0.30), plus uniform field stars,
in the three Gaia EDR3 bands.  It then fits the catalog with GRID1 alone and
with both grids (``magfit.fit(grid2=...)``) and writes one row per fit to
OUTFILE (FITS): the true and fitted parameters, the fitted f2 and the
log likelihood.  The test shows whether a helium spread biases the
one-population distance and whether the two-population fit removes the
bias.  DMH2 is grid2's [M/H] minus grid1's at the same [Fe/H] (default 0).  The output is written in one step, so a preempted job can rerun.
"""
import os, sys, time
import numpy as np
from astropy.table import Table, vstack
from chronos import isochrone, magfit

NAMES = ['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG']
TRUE = dict(logage=10.08, metal=-1.0, ext=0.1, distmod=15.0)


def simulate(grid1, grid2, f2, nstars=3000, nfield=600, maglim=19.5, seed=1, dmh2=0.0):
    """
    Two-population synthetic catalog.

    Parameters
    ----------
    grid1, grid2 : IsoGrid
       Grids of the first and second populations.
    f2 : float
       Fraction of the members drawn from grid2 (0-1).
    nstars : int, optional
       Number of members after the magnitude cut.  Default 3000.
    nfield : int, optional
       Number of uniform field stars.  Default 600.
    maglim : float, optional
       Faint limit in G (mag).  Default 19.5.
    seed : int, optional
       Random seed.
    dmh2 : float, optional
       [M/H] offset of the second population (dex).  Default 0.

    Returns
    -------
    cat : astropy.table.Table
       Photometry, errors, MEMBER and POP (1 or 2; 0 for field stars).
    """
    n2 = int(round(f2*nstars))
    n1 = nstars - n2
    parts = []
    args = (TRUE['logage'], TRUE['metal'], TRUE['ext'], TRUE['distmod'])
    if n1 > 0:
        c = magfit.simulate_cluster(grid1, NAMES, *args, nstars=n1, nfield=nfield,
                                    maglim=[maglim, np.inf, np.inf], seed=seed)
        c['POP'] = np.where(c['MEMBER'], 1, 0)
        parts.append(c)
    if n2 > 0:
        args2 = (TRUE['logage'], TRUE['metal']+dmh2, TRUE['ext'], TRUE['distmod'])
        c = magfit.simulate_cluster(grid2, NAMES, *args2, nstars=n2, nfield=0 if n1 > 0 else nfield,
                                    maglim=[maglim, np.inf, np.inf], seed=seed+1000)
        c['POP'] = np.where(c['MEMBER'], 2, 0)
        parts.append(c)
    return vstack(parts)


if __name__ == '__main__':
    g1file, g2file, outfile = sys.argv[1:4]
    f2 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    maxlabel = int(sys.argv[5]) if len(sys.argv) > 5 else 7
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    dmh2 = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
    if os.path.exists(outfile):
        sys.exit(0)
    grid1, grid2 = isochrone.load(g1file), isochrone.load(g2file)
    cat = simulate(grid1, grid2, f2, seed=seed, dmh2=dmh2)
    la = np.log10(grid1.ages)
    rows = []
    for label, g2 in [('one-pop', None), ('two-pop', grid2)]:
        t0 = time.time()
        out, like = magfit.fit(cat, NAMES, grid1, NAMES, caterrnames=[n+'_ERR' for n in NAMES],
                               maglim=[19.5, np.inf, np.inf], logages=la[la >= 9.5],
                               avs=[0, 0.1, 0.25, 0.5], mus=np.arange(13.0, 17.01, 0.5),
                               maxlabel=maxlabel, grid2=g2, metal2_offset=dmh2)
        out['fit'] = label; out['f2_true'] = f2; out['maxlabel'] = maxlabel; out['seed'] = seed
        for k, v in TRUE.items():
            out[k+'_true'] = v
        out['time'] = time.time()-t0
        rows.append(out)
        print('%s f2_true=%.2f maxlabel=%d: logage=%.3f [M/H]=%.2f A_V=%.3f mu=%.3f f2=%.2f lnL=%.1f (%.0f s)' %
              (label, f2, maxlabel, out['logage'][0], out['metal'][0], out['ext'][0], out['distmod'][0],
               out['f2'][0], out['lnlike'][0], out['time'][0]), flush=True)
    res = vstack(rows)
    tmp = outfile+'.tmp%d' % os.getpid()
    res.write(tmp, format='fits', overwrite=True)
    os.rename(tmp, outfile)
