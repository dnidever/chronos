#!/usr/bin/env python
"""Compare GC fit distances with Baumgardt & Vasiliev (2021) and Harris (2010).
Usage: compare_bv21.py OUTDIR [OUTDIR2 ...]"""
import sys,glob,re,os
import numpy as np
from astropy.table import Table,vstack
here = os.path.dirname(os.path.abspath(__file__))
bv = {}
for l in open(os.path.join(here,'bv21_distances.txt')):
    if l.startswith('#'): continue
    p = l.split(); bv[p[0]] = (float(p[3]),float(p[4]))
def norm(n):
    """
    Normalize a cluster name for matching (upper case, no spaces, no
    leading zeros after NGC).

    Parameters
    ----------
    n : str
       Cluster name, e.g. 'NGC 0104'.

    Returns
    -------
    name : str
       Normalized name, e.g. 'NGC104'.
    """
    n = n.upper().replace(' ','')
    return re.sub(r'^NGC0*','NGC',n)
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
    tabs = []
    for f in sorted(glob.glob(d+'/*.fits')):
        u = Table.read(f)
        for c in u.colnames:
            if u[c].dtype.kind in 'SU': u[c] = np.asarray(u[c]).astype(str).astype('U80')
        tabs.append(u)
    t = vstack(tabs)
    ids = [norm(c) for c in t['cluster']]
    t['mu_bv'] = [5*np.log10(bv[i][0]*1e3)-5 if i in bv else np.nan for i in ids]
    t['mu_bv_err'] = [5/np.log(10)*bv[i][1]/bv[i][0] if i in bv else np.nan for i in ids]
    t['mu_h'] = t['harris_dmodv']-3.1*t['harris_ebv']
    low = (t['harris_ebv']<0.3)&(t['cluster']!='NGC5139')
    print('\n==== %s  (unmatched: %s)' % (d,sorted(set(c for c,i in zip(t['cluster'],ids) if i not in bv))))
    for bs in ['cmd2','gaia3']:
        u = t[low&(t['bandset']==bs)&np.isfinite(t['mu_bv'])]
        if len(u)==0: continue
        dbv = u['distmod']-u['mu_bv']; dh = u['distmod']-u['mu_h']; hb = u['mu_h']-u['mu_bv']
        print('%-5s N=%2d  fit-BV21 %+.3f (%.3f)   fit-Harris %+.3f (%.3f)   Harris-BV21 %+.3f (%.3f)   median BV21 err %.3f' % (
            bs,len(u),np.median(dbv),mad(dbv),np.median(dh),mad(dh),np.median(hb),mad(hb),np.median(u['mu_bv_err'])))
        if bs=='gaia3':
            for r in u[np.argsort(u['mu_bv'])]:
                print('   %-9s fit %.2f  BV21 %.2f  Harris %.2f  d %+.2f  [M/H] %+.2f  logage %.3f' % (
                    r['cluster'],r['distmod'],r['mu_bv'],r['mu_h'],r['distmod']-r['mu_bv'],r['metal'],r['logage']))
