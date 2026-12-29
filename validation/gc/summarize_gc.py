#!/usr/bin/env python
"""Compare GC fits with Harris (2010).  Usage: summarize_gc.py OUTDIR [OUTDIR2 ...]
Prints a per-cluster table and median/robust-scatter of the differences for the
low-reddening (E(B-V)<0.3) clusters, per band set.  mu0(Harris) = (m-M)_V - 3.1 E(B-V)."""
import sys,glob
import numpy as np
from astropy.table import Table,vstack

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

for d in sys.argv[1:]:
    fs = sorted(glob.glob(d+'/*.fits'))
    if not fs:
        print(d,'no results'); continue
    tabs = []
    for f in fs:
        u = Table.read(f)
        for c in u.colnames:
            if u[c].dtype.kind in 'SU':
                u[c] = np.asarray(u[c]).astype(str).astype('U80')
        tabs.append(u)
    t = vstack(tabs)
    t['mu0_h'] = t['harris_dmodv']-3.1*t['harris_ebv']
    t['av_h'] = 3.1*t['harris_ebv']
    low = (t['harris_ebv']<0.3)&(t['cluster']!='NGC5139')
    print('\n==== %s: %d fits' % (d,len(t)))
    for bs in ['cmd2','gaia3']:
        u = t[low&(t['bandset']==bs)]
        if len(u)==0: continue
        dm = u['distmod']-u['mu0_h']; da = u['ext']-u['av_h']; dz = u['metal']-u['harris_feh']
        edge = np.sum(u['logage']>10.19)
        print('%-5s N=%2d  dmu %+.2f (%.2f)  dA_V %+.2f (%.2f)  [M/H]-[Fe/H] %+.2f (%.2f)  logage med %.3f (%.3f)  at age edge: %d  at [M/H] edge: %d' % (
            bs,len(u),np.median(dm),mad(dm),np.median(da),mad(da),np.median(dz),mad(dz),
            np.median(u['logage']),mad(u['logage']),edge,np.sum(u['metal']<-2.18)))
        if 'dav' in u.colnames:
            print('      sigma(A_V) median %.3f (16-84%%: %.3f-%.3f)' % (np.median(u['dav']),*np.percentile(u['dav'],[16,84])))
    hi = (~low)&(t['cluster']!='NGC5139')
    for bs in ['gaia3']:
        u = t[hi&(t['bandset']==bs)]
        if len(u)==0: continue
        dm = u['distmod']-u['mu0_h']; da = u['ext']-u['av_h']
        print('high-E(B-V) %-5s N=%2d  dmu %+.2f (%.2f)  dA_V %+.2f (%.2f)  |dmu|<0.3: %d' % (
            bs,len(u),np.median(dm),mad(dm),np.median(da),mad(da),np.sum(np.abs(dm)<0.3)))
        if 'dav' in u.colnames:
            print('      sigma(A_V) median %.3f' % np.median(u['dav']))
