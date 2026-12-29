#!/usr/bin/env python
"""Run synthetic test cases.  Usage: run_case.py CASEFILE OUTDIR i0 [i1]
Environment: CHRONOS_BINARIES=1 fits with the binary model; CHRONOS_MCMC=1 also
runs emcee (32 walkers x CHRONOS_NSTEPS steps, default 1500) for the errors;
CHRONOS_KINDS=perfect:binaries limits the case kinds (colon-separated); CHRONOS_BANDSETS=all5 limits band sets.
Runs case ids i0..i1-1 (default one case).  Skips cases whose output exists;
each output is written to a temp file and renamed, so preempted jobs restart cleanly."""
import os,sys,time,traceback
import numpy as np
from astropy.table import Table
from chronos import isochrone,magfit

BANDS = {'cmd2':['GAIAEDR3_GMAG','GAIAEDR3_GRPMAG'],
         'gaia3':['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG'],
         'all5':['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG','TMASS_JMAG','TMASS_KSMAG']}
ALL = BANDS['all5']
MAGLIM = 20.5   # G-band limit, as for a Gaia catalog

casefile,outdir = sys.argv[1],sys.argv[2]
i0 = int(sys.argv[3]); i1 = int(sys.argv[4]) if len(sys.argv)>4 else i0+1
cases = [l.split() for l in open(casefile) if not l.startswith('#')]
os.makedirs(outdir,exist_ok=True)
grid = isochrone.load()
BINARIES = os.environ.get('CHRONOS_BINARIES','0')=='1'
MCMC = os.environ.get('CHRONOS_MCMC','0')=='1'
NSTEPS = int(os.environ.get('CHRONOS_NSTEPS','1500'))
KINDS = os.environ.get('CHRONOS_KINDS')
KINDS = KINDS.split(':') if KINDS else None
BSETS = os.environ.get('CHRONOS_BANDSETS')
BSETS = BSETS.split(':') if BSETS else None
la_nodes = np.log10(grid.ages)

for c in cases[i0:i1]:
    cid,kind = c[0],c[1]
    la,mh,av,mu = map(float,c[2:6]); nst,nfd = int(c[6]),int(c[7]); binfrac = float(c[8])
    bs,seed = c[9],int(c[10])
    outfile = os.path.join(outdir,'case%s.fits' % cid)
    if os.path.exists(outfile):
        continue
    if (KINDS and kind not in KINDS) or (BSETS and bs not in BSETS):
        continue
    t0 = time.time()
    res = Table()
    res['id'] = [int(cid)]; res['kind'] = [kind]; res['bandset'] = [bs]
    for n,v in zip(['logage','metal','ext','distmod'],[la,mh,av,mu]):
        res['true_'+n] = [v]
    res['nstars_true'] = nst; res['nfield_true'] = nfd; res['binfrac'] = binfrac; res['seed'] = seed
    try:
        # same seed -> identical stars for every band set
        cat = magfit.simulate_cluster(grid,ALL,la,mh,av,mu,nstars=nst,nfield=nfd,
                                      maglim=[MAGLIM]+[np.inf]*4,binfrac=binfrac,seed=seed)
        names = BANDS[bs]
        maglim = [MAGLIM]+[np.inf]*(len(names)-1)
        out,like = magfit.fit(cat,names,grid,names,caterrnames=[n+'_ERR' for n in names],
                              maglim=maglim,logages=la_nodes[la_nodes>=9.4],
                              avs=[0,0.25,0.5,1.0,1.5],mus=np.arange(10.0,19.01,0.5),
                              binaries=BINARIES,mcmc=MCMC,nsteps=NSTEPS)
        for n in ['logage','metal','ext','distmod']:
            res[n] = out[n]; res[n+'err'] = out[n+'err']
        res['fcluster'] = out['fcluster']; res['lnlike'] = out['lnlike']
        res['fbinary'] = out['fbinary']; res['binmodel'] = BINARIES; res['mcmc'] = MCMC
        if MCMC:
            res['median'] = out['median']
        res["fc_true"] = nst/(nst+nfd)
        # membership quality at the best fit
        best = [out[n][0] for n in ['logage','metal','ext','distmod']]
        pm = like.membership(best,fc=out['fcluster'][0])
        mem = np.asarray(cat['MEMBER'])
        res['pmem_members'] = np.mean(pm[mem]); res['pmem_field'] = np.mean(pm[~mem])
        res['status'] = 'ok'
    except Exception as e:
        traceback.print_exc()
        res['status'] = 'fail: '+str(e)[:60]
    res['time'] = time.time()-t0
    tmp = outfile+'.tmp%d' % os.getpid()
    res.write(tmp,format='fits',overwrite=True)
    os.rename(tmp,outfile)
    print(cid,kind,bs,res['status'][0],'%.0fs' % res['time'][0],flush=True)
