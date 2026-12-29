#!/usr/bin/env python
"""Fit Gaia EDR3 PM-cut globular-cluster catalogs with the magnitude-space likelihood.

Usage: run_gc.py CATDIR OUTDIR CLUSTER [CLUSTER ...]
Environment: CHRONOS_GMAX (faint limit, default 19.5), CHRONOS_BINARIES=1,
CHRONOS_MAXLABEL (3 = no HB/AGB in the model), CHRONOS_DIFFRED=1 (fit sigma(A_V)),
CHRONOS_AVMAX (top of the coarse A_V scan, default 2).
For each cluster: stars with finite G/BP/RP outside one half-light radius
(BP/RP are blended in the cores), 13.5<=G<=19.5, at most 8000 stars, fitted
with (G,RP) [one CMD] and (G,BP,RP).  Writes OUTDIR/<cluster>_<bands>.fits
(skips existing) and a CMD figure.
"""
import os,sys,time,traceback
import numpy as np
from astropy.table import Table
from chronos import isochrone,magfit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

catdir,outdir = sys.argv[1],sys.argv[2]
clusters = sys.argv[3:]
os.makedirs(outdir,exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
harris = Table.read(os.path.join(here,'harris_mwgc.fits'),1)
hid = np.char.upper(np.char.replace(np.char.strip(np.asarray(harris['ID']).astype(str)),' ','')).astype(str)
grid = isochrone.load()
la = np.log10(grid.ages)
GMIN,NMAX = 13.5,8000
GMAX = float(os.environ.get('CHRONOS_GMAX','19.5'))
BINARIES = os.environ.get('CHRONOS_BINARIES','0')=='1'
MAXLABEL = int(os.environ.get('CHRONOS_MAXLABEL','7'))
DIFFRED = os.environ.get('CHRONOS_DIFFRED','0')=='1'
AVMAX = float(os.environ.get('CHRONOS_AVMAX','2.0'))
BANDSETS = {'cmd2':(['GMAG','RP'],['GERR','RPERR'],['GAIAEDR3_GMAG','GAIAEDR3_GRPMAG']),
            'gaia3':(['GMAG','BP','RP'],['GERR','BPERR','RPERR'],['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG'])}

for cl in clusters:
    try:
        cat = Table.read(os.path.join(catdir,cl+'_gaiaedr3_pmcut.fits'))
        h = harris[hid==cl.upper()][0]
        ra0,dec0 = h['RA']*15.0,h['DEC']
        rh = h['RH'] if h['RH']<1e5 else 1.0
        dra = (np.asarray(cat['RA'])-ra0)*np.cos(np.deg2rad(dec0))
        r = 60*np.hypot(dra,np.asarray(cat['DEC'])-dec0)   # arcmin
        g = np.asarray(cat['GMAG'],float)
        ok = np.isfinite(g)&np.isfinite(np.asarray(cat['BP'],float))&np.isfinite(np.asarray(cat['RP'],float))
        for e in ['GERR','BPERR','RPERR']:
            ok &= np.isfinite(np.asarray(cat[e],float))&(np.asarray(cat[e],float)>0)
        ok &= (g>=GMIN)&(g<=GMAX)&(r>=rh)
        sub = cat[ok]
        rng = np.random.default_rng(1)
        if len(sub)>NMAX:
            sub = sub[np.sort(rng.choice(len(sub),NMAX,replace=False))]
        for bs,(cn,en,iso) in BANDSETS.items():
            outfile = os.path.join(outdir,'%s_%s.fits' % (cl,bs))
            if os.path.exists(outfile):
                continue
            t0 = time.time()
            data = Table()
            for c,i in zip(cn,iso): data[i] = sub[c]
            for e,i in zip(en,iso): data[i+'_ERR'] = sub[e]
            maglim = [GMAX]+[np.inf]*(len(iso)-1)
            brightlim = [GMIN]+[-np.inf]*(len(iso)-1)
            out,like = magfit.fit(data,iso,grid,iso,caterrnames=[i+'_ERR' for i in iso],sigsys=0.01,
                                  maglim=maglim,brightlim=brightlim,
                                  logages=la[la>=9.5],avs=[a for a in [0,0.1,0.25,0.5,0.75,1.0,1.5,2.0,2.5,3.0,4.0,5.0] if a<=AVMAX],
                                  mus=np.arange(10.0,18.01,0.5),binaries=BINARIES,maxlabel=MAXLABEL,diffred=DIFFRED)
            out['gmax'] = GMAX; out['binmodel'] = BINARIES; out['maxlabel'] = MAXLABEL; out['diffred'] = DIFFRED
            out['cluster'] = cl; out['bandset'] = bs; out['nused'] = len(sub); out['rh_arcmin'] = rh
            out['harris_feh'] = h['FEH']; out['harris_ebv'] = h['EBV']; out['harris_dmodv'] = h['DMOD']
            out['harris_rsun'] = h['RSUN']; out['time'] = time.time()-t0
            tmp = outfile+'.tmp%d' % os.getpid()
            out.write(tmp,format='fits',overwrite=True); os.rename(tmp,outfile)
            # figure
            best = [out[n][0] for n in ['logage','metal','ext','distmod']]
            pm = like.membership(best,fc=out['fcluster'][0])
            mph,w,lab = like.model(best)
            fig,ax = plt.subplots(figsize=(5,7))
            col = like.phot[:,0]-like.phot[:,-1]
            sc = ax.scatter(col,like.phot[:,0],c=pm,s=2,cmap='viridis',vmin=0,vmax=1)
            ax.plot(mph[:,0]-mph[:,-1],mph[:,0],'r.',ms=1)
            ax.invert_yaxis(); ax.set_xlabel('G - RP'); ax.set_ylabel('G')
            ax.set_title('%s %s: logage=%.2f [M/H]=%.2f A_V=%.2f mu=%.2f' % (cl,bs,*best),fontsize=8)
            plt.colorbar(sc,label='P(member)')
            fig.savefig(os.path.join(outdir,'%s_%s.png' % (cl,bs)),dpi=120,bbox_inches='tight'); plt.close(fig)
            print(cl,bs,'logage=%.3f metal=%.2f A_V=%.2f mu=%.2f fc=%.2f N=%d %.0fs' % (*best,out['fcluster'][0],len(sub),out['time'][0]),flush=True)
    except Exception:
        traceback.print_exc()
