#!/usr/bin/env python
"""Fit Gaia EDR3 PM-cut globular-cluster catalogs with the magnitude-space likelihood.

Usage: run_gc.py CATDIR OUTDIR CLUSTER [CLUSTER ...]
Environment: CHRONOS_GMAX (faint limit, default 19.5), CHRONOS_BINARIES=1,
CHRONOS_MAXLABEL (3 = no HB/AGB in the model), CHRONOS_DIFFRED=1 (fit sigma(A_V)),
CHRONOS_AVMAX (top of the coarse A_V scan, default 2),
CHRONOS_RMIN (inner radius in half-light radii, default 1),
CHRONOS_CSTAR (keep stars with |C*| < CSTAR sigma_C*, the corrected BP/RP
flux excess of Riello et al. 2021; default 0 = no cut),
CHRONOS_FIXMU=bv21 (fix the distance modulus at Baumgardt & Vasiliev 2021),
CHRONOS_BANDSETS (comma-separated subset of cmd2,gaia3; default both),
CHRONOS_GRID (isochrone grid FITS file; default the packaged PARSEC grid).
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

# Gaia EDR3 photometric zero points (Vega), Riello et al. (2021)
ZP = {'G':25.6874,'BP':25.3385,'RP':24.7479}


def cstar(g,bp,rp):
    """
    Corrected BP/RP flux excess factor C* of Riello et al. (2021).

    The excess factor C = (f_BP + f_RP) / f_G is rebuilt from the
    magnitudes with the EDR3 zero points, and the color-dependent expected
    value (their Table 2) is subtracted.  Blended sources, whose BP and RP
    windows hold extra flux, have C* > 0.

    Parameters
    ----------
    g, bp, rp : numpy.ndarray
       Gaia EDR3 G, BP and RP magnitudes.

    Returns
    -------
    cs : numpy.ndarray
       C* for each star.
    sig : numpy.ndarray
       Expected 1-sigma scatter of C* for well-behaved isolated sources, as
       a function of G (Riello et al. 2021, Eq. 18).
    """
    flux = lambda m,zp: 10**(-0.4*(m-zp))
    c = (flux(bp,ZP['BP'])+flux(rp,ZP['RP']))/flux(g,ZP['G'])
    x = bp-rp
    f = np.where(x<0.5,1.154360+0.033772*x+0.032277*x**2,
                 np.where(x<4.0,1.162004+0.011464*x+0.049255*x**2-0.005879*x**3,
                          1.057572+0.140537*x))
    sig = 0.0059898+8.817481e-12*g**7.618399
    return c-f,sig


def read_bv21(path):
    """
    Read the Baumgardt & Vasiliev (2021) distance table.

    Parameters
    ----------
    path : str
       bv21_distances.txt (columns id ra dec rsun_kpc rsun_err).

    Returns
    -------
    mu : dict
       Distance modulus (mag) keyed by cluster id.
    """
    mu = {}
    for l in open(path):
        if l.startswith('#'):
            continue
        p = l.split()
        mu[p[0]] = 5*np.log10(float(p[3])*1e3)-5
    return mu


catdir,outdir = sys.argv[1],sys.argv[2]
clusters = sys.argv[3:]
os.makedirs(outdir,exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
harris = Table.read(os.path.join(here,'harris_mwgc.fits'),1)
hid = np.char.upper(np.char.replace(np.char.strip(np.asarray(harris['ID']).astype(str)),' ','')).astype(str)
GRIDFILE = os.environ.get('CHRONOS_GRID') or None
# Optional second-population grid (e.g., helium-enhanced): two-population fit
GRID2FILE = os.environ.get('CHRONOS_GRID2') or None
DMH2 = float(os.environ.get('CHRONOS_DMH2','0'))   # [M/H]_2 - [M/H]_1 at fixed [Fe/H]
grid = isochrone.load(GRIDFILE)
grid2 = isochrone.load(GRID2FILE) if GRID2FILE else None
la = np.log10(grid.ages)
GMIN,NMAX = 13.5,8000
GMAX = float(os.environ.get('CHRONOS_GMAX','19.5'))
BINARIES = os.environ.get('CHRONOS_BINARIES','0')=='1'
MAXLABEL = int(os.environ.get('CHRONOS_MAXLABEL','7'))
DIFFRED = os.environ.get('CHRONOS_DIFFRED','0')=='1'
AVMAX = float(os.environ.get('CHRONOS_AVMAX','2.0'))
RMIN = float(os.environ.get('CHRONOS_RMIN','1.0'))
CSTAR = float(os.environ.get('CHRONOS_CSTAR','0'))
FIXMU = os.environ.get('CHRONOS_FIXMU','')
# Fixed metallicity: [M/H] = Harris [Fe/H] + CHRONOS_FIXMH (e.g. 0.25 for the
# alpha-enhancement correction); empty = free
FIXMH = os.environ.get('CHRONOS_FIXMH','')
# Gaussian [M/H] prior "offset,sigma": mean Harris [Fe/H] + offset; empty = none
PRIORMH = os.environ.get('CHRONOS_PRIORMH','')
BV21 = read_bv21(os.path.join(here,'bv21_distances.txt'))
BANDSETS = {'cmd2':(['GMAG','RP'],['GERR','RPERR'],['GAIAEDR3_GMAG','GAIAEDR3_GRPMAG']),
            'gaia3':(['GMAG','BP','RP'],['GERR','BPERR','RPERR'],['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG'])}
if os.environ.get('CHRONOS_BANDSETS'):
    BANDSETS = {k:BANDSETS[k] for k in os.environ['CHRONOS_BANDSETS'].split(',')}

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
        ok &= (g>=GMIN)&(g<=GMAX)&(r>=RMIN*rh)
        ncstar = 0
        if CSTAR>0:
            with np.errstate(invalid='ignore'):
                cs,csig = cstar(g,np.asarray(cat['BP'],float),np.asarray(cat['RP'],float))
                bad = ok&~(np.abs(cs)<CSTAR*csig)
            ncstar = int(np.sum(bad))
            ok &= ~bad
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
            fixed = None
            if FIXMU=='bv21':
                if cl not in BV21:
                    print(cl,'not in BV21; skipped',flush=True)
                    continue
                fixed = {'distmod':BV21[cl]}
            if FIXMH!='':
                fixed = dict(fixed or {})
                fixed['metal'] = float(np.clip(h['FEH']+float(FIXMH),grid.minmetal+1e-3,grid.maxmetal-1e-3))
            priors = None
            if PRIORMH:
                off,sig = (float(x) for x in PRIORMH.split(':'))
                priors = {'metal':(h['FEH']+off,sig)}
            out,like = magfit.fit(data,iso,grid,iso,caterrnames=[i+'_ERR' for i in iso],sigsys=0.01,
                                  maglim=maglim,brightlim=brightlim,fixed=fixed,
                                  logages=la[la>=9.5],avs=[a for a in [0,0.1,0.25,0.5,0.75,1.0,1.5,2.0,2.5,3.0,4.0,5.0] if a<=AVMAX],
                                  mus=np.arange(10.0,18.01,0.5),binaries=BINARIES,maxlabel=MAXLABEL,diffred=DIFFRED,
                                  grid2=grid2,metal2_offset=DMH2,
                                  priors=priors)
            out['gmax'] = GMAX; out['binmodel'] = BINARIES; out['maxlabel'] = MAXLABEL; out['diffred'] = DIFFRED
            out['rmin'] = RMIN; out['cstar'] = CSTAR; out['ncstar_cut'] = ncstar; out['fixmu'] = FIXMU or 'none'
            out['fixmh'] = FIXMH or 'none'
            out['priormh'] = PRIORMH or 'none'
            out['mu_bv21'] = BV21.get(cl,np.nan)
            out['grid'] = os.path.basename(GRIDFILE) if GRIDFILE else 'parsec'
            out['grid2'] = os.path.basename(GRID2FILE) if GRID2FILE else 'none'
            out['dmh2'] = DMH2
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
