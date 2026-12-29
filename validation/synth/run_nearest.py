#!/usr/bin/env python
"""Fit synthetic cases with the ORIGINAL Chronos method (method='nearest':
grid search + nearest-isochrone-point chi-square) for comparison with the
magnitude-space likelihood.  Same cases, same stars (same seeds), same
coarse grid as run_case.py.  Usage: run_nearest.py CASEFILE OUTDIR i0 [i1]
Environment: CHRONOS_KINDS, CHRONOS_BANDSETS as in run_case.py; CHRONOS_REJECT=1
(outlier rejection), CHRONOS_NOFIELD=1 (members only)."""
import os,sys,time,traceback
import numpy as np
from astropy.table import Table
import chronos
from chronos import isochrone,magfit

BANDS = {'cmd2':['GAIAEDR3_GMAG','GAIAEDR3_GRPMAG'],
         'gaia3':['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG'],
         'all5':['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG','TMASS_JMAG','TMASS_KSMAG']}
ALL = BANDS['all5']
MAGLIM = 20.5
casefile,outdir = sys.argv[1],sys.argv[2]
i0 = int(sys.argv[3]); i1 = int(sys.argv[4]) if len(sys.argv)>4 else i0+1
cases = [l.split() for l in open(casefile) if not l.startswith('#')]
os.makedirs(outdir,exist_ok=True)
grid = isochrone.load()
KINDS = os.environ.get('CHRONOS_KINDS'); KINDS = KINDS.split(':') if KINDS else None
BSETS = os.environ.get('CHRONOS_BANDSETS'); BSETS = BSETS.split(':') if BSETS else None
la_nodes = np.log10(grid.ages)
REJECT = os.environ.get('CHRONOS_REJECT','0')=='1'      # old method's 3-sigma outlier rejection
NOFIELD = os.environ.get('CHRONOS_NOFIELD','0')=='1'    # fit members only
for c in cases[i0:i1]:
    cid,kind = c[0],c[1]
    la,mh,av,mu = map(float,c[2:6]); nst,nfd = int(c[6]),int(c[7]); binfrac = float(c[8])
    bs,seed = c[9],int(c[10])
    outfile = os.path.join(outdir,'case%s.fits' % cid)
    if os.path.exists(outfile): continue
    if (KINDS and kind not in KINDS) or (BSETS and bs not in BSETS): continue
    t0 = time.time()
    res = Table()
    res['id'] = [int(cid)]; res['kind'] = [kind]; res['bandset'] = [bs]
    for n,v in zip(['logage','metal','ext','distmod'],[la,mh,av,mu]):
        res['true_'+n] = [v]
    res['nstars_true'] = nst; res['nfield_true'] = nfd; res['binfrac'] = binfrac; res['seed'] = seed
    try:
        cat = magfit.simulate_cluster(grid,ALL,la,mh,av,mu,nstars=nst,nfield=nfd,
                                      maglim=[MAGLIM]+[np.inf]*4,binfrac=binfrac,seed=seed)
        if NOFIELD:
            cat = cat[np.asarray(cat['MEMBER'])]
        names = BANDS[bs]
        out,iso = chronos.fit(cat,catnames=names,isonames=names,grid=grid,
                              caterrnames=[n+'_ERR' for n in names],method='nearest',
                              ages=10**la_nodes[la_nodes>=9.4],metals=grid.metals,
                              extinctions=[0,0.25,0.5,1.0,1.5],distmod=np.arange(10.0,19.01,0.5),reject=REJECT)
        res['logage'] = np.log10(out['age'][0])
        res['logageerr'] = out['ageerr'][0]/(out['age'][0]*np.log(10))
        for n in ['metal','ext','distmod']:
            res[n] = out[n][0]; res[n+'err'] = out[n+'err'][0]
        res['reject'] = REJECT; res['nofield'] = NOFIELD
        res['status'] = 'ok'
    except Exception as e:
        traceback.print_exc()
        res['status'] = 'fail: '+str(e)[:60]
    res['time'] = time.time()-t0
    tmp = outfile+'.tmp%d' % os.getpid()
    res.write(tmp,format='fits',overwrite=True); os.rename(tmp,outfile)
    print(cid,kind,bs,res['status'][0],'%.0fs' % res['time'][0],flush=True)
