#!/usr/bin/env python
"""Usage: run_mismatch.py CASEFILE MISTGRID OUTDIR i0 [i1]   (restartable)"""
import os,sys,time,traceback
import numpy as np
from astropy.table import Table
from chronos import isochrone,magfit

BANDS = {'cmd2':['DECAM_GMAG','DECAM_IMAG'],
         'griz':['DECAM_GMAG','DECAM_RMAG','DECAM_IMAG','DECAM_ZMAG'],
         'ugriz':['DECAM_GMAG','DECAM_RMAG','DECAM_IMAG','DECAM_ZMAG','DECAM_UMAG']}
ALL = BANDS['ugriz']
MAGLIM = 22.0
casefile,mistfile,outdir = sys.argv[1:4]
i0 = int(sys.argv[4]); i1 = int(sys.argv[5]) if len(sys.argv)>5 else i0+1
cases = [l.split() for l in open(casefile) if not l.startswith('#')]
os.makedirs(outdir,exist_ok=True)
parsec = isochrone.load()
mist = isochrone.load(mistfile)
for c in cases[i0:i1]:
    cid,kind = c[0],c[1]
    la,mh,av,mu = map(float,c[2:6]); bs,seed = c[6],int(c[7])
    outfile = os.path.join(outdir,'case%s.fits' % cid)
    if os.path.exists(outfile):
        continue
    t0 = time.time()
    res = Table()
    res['id'] = [int(cid)]; res['kind'] = [kind]; res['bandset'] = [bs]
    for n,v in zip(['logage','metal','ext','distmod'],[la,mh,av,mu]):
        res['true_'+n] = [v]
    try:
        cat = magfit.simulate_cluster(mist,ALL,la,mh,av,mu,nstars=1500,nfield=300,
                                      maglim=[MAGLIM]+[np.inf]*4,seed=seed)
        fitgrid = parsec if kind=='mist2parsec' else mist
        lan = np.log10(fitgrid.ages)
        names = BANDS[bs]
        out,like = magfit.fit(cat,names,fitgrid,names,caterrnames=[n+'_ERR' for n in names],
                              maglim=[MAGLIM]+[np.inf]*(len(names)-1),
                              logages=lan[(lan>=9.4)&(lan<=10.2)],metals=fitgrid.metals[(fitgrid.metals>=-2.6)&(fitgrid.metals<=0.6)],
                              avs=[0,0.25,0.5,1.0,1.5],mus=np.arange(10.0,18.01,0.5))
        for n in ['logage','metal','ext','distmod']:
            res[n] = out[n]; res[n+'err'] = out[n+'err']
        res['fcluster'] = out['fcluster']; res['lnlike'] = out['lnlike']; res['fc_true'] = 1500/1800.
        res['nstars_true'] = 1500; res['binfrac'] = 0.0
        res['status'] = 'ok'
    except Exception as e:
        traceback.print_exc(); res['status'] = 'fail: '+str(e)[:60]
    res['time'] = time.time()-t0
    tmp = outfile+'.tmp%d' % os.getpid()
    res.write(tmp,format='fits',overwrite=True); os.rename(tmp,outfile)
    print(cid,kind,bs,res['status'][0],'%.0fs' % res['time'][0],flush=True)
