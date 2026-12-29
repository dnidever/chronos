#!/usr/bin/env python
"""Summarize synthetic tests: bias, robust scatter and pull widths (Hessian error coverage)."""
import sys,glob
import numpy as np
from astropy.table import Table,vstack
outdir = sys.argv[1] if len(sys.argv)>1 else 'out'
def _read(f):
    """
    Read one case result with string columns at a common width, so the
    tables can be stacked.

    Parameters
    ----------
    f : str
       FITS file name.

    Returns
    -------
    tab : astropy.table.Table
       The one-row result table.
    """
    t = Table.read(f)
    for c in ['kind','bandset','status']:   # unify string widths before stacking
        t[c] = np.asarray(t[c]).astype(str).astype('U80')
    return t
tabs = [_read(f) for f in sorted(glob.glob(outdir+'/case*.fits'))]
t = vstack(tabs)
ok = np.char.startswith(np.asarray(t['status'],str),'ok')
print('%d cases, %d ok, median time %.0f s, total %.1f core-h' % (len(t),ok.sum(),np.median(t['time']),np.sum(t['time'])/3600))
t = t[ok]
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
pars = ['logage','metal','ext','distmod']
print('%-9s %-6s %4s | ' % ('kind','bands','N') + ' | '.join('%-24s' % (p+' bias/scat/pull') for p in pars) + ' | fc-fctrue')
for kind in np.unique(t['kind']):
    order = ['cmd2','gaia3','all5','griz','ugriz']
    for bs in [b for b in order if b in set(np.asarray(t['bandset'],str))]:
        s = t[(t['kind']==kind)&(t['bandset']==bs)]
        if len(s)==0: continue
        cols = []
        for p in pars:
            d = s[p]-s['true_'+p]
            pull = d/s[p+'err']
            cols.append('%+.3f %.3f %5.2f       ' % (np.median(d),mad(d),mad(pull[np.isfinite(pull)])))
        fcd = np.median(s['fcluster']-s['fc_true']) if 'fc_true' in s.colnames else np.nan
        fbs = ''
        if 'fbinary' in s.colnames and np.any(np.isfinite(s['fbinary'])):
            fbs = '  fb-fbtrue %+.3f' % np.nanmedian(s['fbinary']-s['binfrac'])
        print('%-9s %-6s %4d | ' % (kind,bs,len(s)) + ' | '.join(cols) + ' | %+.3f' % fcd + fbs)
# precision vs number of stars
s = t[t['kind']=='nstars'] if 'nstars_true' in t.colnames else t[:0]
if len(s):
    print('\nscatter vs N members (all5):')
    for n in np.unique(s['nstars_true']):
        u = s[s['nstars_true']==n]
        print('  N=%5d: ' % n + '  '.join('%s %.3f' % (p,mad(u[p]-u['true_'+p])) for p in pars))
