#!/usr/bin/env python
"""Old (nearest-point) vs new (magnitude-space likelihood) on the same cases.
Usage: compare_methods.py OUTDIR_OLD OUTDIR_NEW"""
import sys,glob
import numpy as np
from astropy.table import Table,vstack
def load(d):
    """
    Read all case results in a directory into one table.

    Parameters
    ----------
    d : str
       Directory of case*.fits files.

    Returns
    -------
    tab : astropy.table.Table
       One row per case with the fitted and true parameters.
    """
    tabs = []
    for f in sorted(glob.glob(d+'/case*.fits')):
        u = Table.read(f)
        for c in ['kind','bandset','status']:
            u[c] = np.asarray(u[c]).astype(str).astype('U80')
        tabs.append(u[['id','kind','bandset','status','logage','metal','ext','distmod',
                       'true_logage','true_metal','true_ext','true_distmod']] if 'logage' in u.colnames else u[['id','kind','bandset','status']])
    return vstack(tabs)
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
    x = np.asarray(x,float); x = x[np.isfinite(x)]
    return 1.4826*np.median(np.abs(x-np.median(x))) if len(x) else np.nan
old,new = load(sys.argv[1]),load(sys.argv[2])
print('%-9s %-6s %-4s %4s | %-15s %-15s %-15s %-15s | %s' % ('kind','bands','meth','N','logage b/s','[M/H] b/s','A_V b/s','mu b/s','|dmu|>0.1  |dlogage|>0.05'))
for kind in ['perfect','binaries','nstars']:
    for bs in ['cmd2','gaia3','all5']:
        for lab,t in [('old',old),('new',new)]:
            u = t[(t['kind']==kind)&(t['bandset']==bs)&np.char.startswith(t['status'],'ok')]
            if len(u)==0: continue
            row = '%-9s %-6s %-4s %4d |' % (kind,bs,lab,len(u))
            for p in ['logage','metal','ext','distmod']:
                d = u[p]-u['true_'+p]; row += ' %+.3f %.3f    ' % (np.median(d),mad(d))
            dmu = np.abs(u['distmod']-u['true_distmod']); dla = np.abs(u['logage']-u['true_logage'])
            row += '| %4.0f%%      %4.0f%%' % (100*np.mean(dmu>0.1),100*np.mean(dla>0.05))
            print(row)
