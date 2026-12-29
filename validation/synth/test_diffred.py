#!/usr/bin/env python
"""Differential-reddening test: simulate clusters with sigma(A_V)=DAV and fit
with and without the dav parameter.  Usage: test_diffred.py OUTDIR I0 I1"""
import os,sys,time
import numpy as np
from astropy.table import Table
from chronos import isochrone,magfit
outdir,i0,i1 = sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
os.makedirs(outdir,exist_ok=True)
grid = isochrone.load()
la_nodes = np.log10(grid.ages)
names = ['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG']
rng = np.random.default_rng(1234)
cases = []
for i in range(60):
    cases.append(dict(logage=rng.uniform(9.6,10.15),metal=rng.uniform(-2.1,0.2),av=rng.uniform(0.3,1.5),
                      mu=rng.uniform(11,14.5),dav=[0.0,0.05,0.1,0.2][i%4]))
for i in range(i0,min(i1,len(cases))):
    c = cases[i]
    for mode in ['nodr','dr']:
        f = '%s/case%03d_%s.fits'%(outdir,i,mode)
        if os.path.exists(f): continue
        t0 = time.time()
        cat = magfit.simulate_cluster(grid,names,c['logage'],c['metal'],c['av'],c['mu'],nstars=1500,nfield=300,
                                      maglim=[20.5,np.inf,np.inf],seed=100+i,dav=c['dav'])
        try:
            out,like = magfit.fit(cat,names,grid,names,caterrnames=[n+'_ERR' for n in names],
                                  maglim=[20.5,np.inf,np.inf],logages=la_nodes[la_nodes>=9.4],
                                  avs=[0,0.25,0.5,1.0,1.5,2.0],mus=np.arange(10.0,19.01,0.5),
                                  diffred=(mode=='dr'),verbose=False)
            out['status'] = 'ok'
        except Exception as e:
            out = Table({'status':['fail: %s'%e]})
        for k,v in c.items(): out['true_'+k] = v
        out['mode'] = mode; out['case'] = i; out['time'] = time.time()-t0
        out.write(f+'.tmp',format='fits',overwrite=True); os.rename(f+'.tmp',f)
        print(i,mode,'%.0fs'%(time.time()-t0),flush=True)
