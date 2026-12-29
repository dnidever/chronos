#!/usr/bin/env python
"""GC paper figures.  Usage: make_gc_figs.py OUTDIR CATDIR FIGDIR
fig_gc_harris.pdf : fitted distance modulus, A_V and [M/H] vs Harris, G/RP and G/BP/RP
fig_gc_cmds.pdf   : four example clusters with the best-fit isochrone and membership
"""
import sys,glob,os
import numpy as np
from astropy.table import Table,vstack
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
outdir,catdir,figdir = sys.argv[1:4]
os.makedirs(figdir,exist_ok=True)
t = vstack([Table.read(f) for f in sorted(glob.glob(outdir+'/*.fits'))])
t['mu0_h'] = t['harris_dmodv']-3.1*t['harris_ebv']; t['av_h'] = 3.1*t['harris_ebv']
low = (t['harris_ebv']<0.3)&(t['cluster']!='NGC5139')
fig,axes = plt.subplots(1,3,figsize=(10,3.4))
spec = [('distmod','mu0_h',r'$\mu_0$'),('ext','av_h',r'$A_V$'),('metal','harris_feh','[M/H] vs [Fe/H]')]
sty = {'cmd2':dict(marker='o',mfc='none',color='#1b6ca8',label=r'$G,G_{\rm RP}$'),
       'gaia3':dict(marker='s',color='#e07b00',label=r'$G,G_{\rm BP},G_{\rm RP}$')}
for ax,(p,h,lab) in zip(axes,spec):
    for bs in ['cmd2','gaia3']:
        u = t[low&(t['bandset']==bs)]
        ax.errorbar(u[h],u[p]-u[h],yerr=u[p+'err'],ls='none',ms=4,**sty[bs])
    ax.axhline(0,color='k',lw=0.5)
    ax.set_xlabel('Harris (2010) '+lab.split(' vs')[0] if 'vs' not in lab else 'Harris [Fe/H]')
    ax.set_ylabel(r'$\Delta$ '+lab)
axes[0].legend(fontsize=7,frameon=False)
fig.tight_layout(); fig.savefig(figdir+'/fig_gc_harris.pdf'); fig.savefig(figdir+'/fig_gc_harris.png',dpi=150)
plt.close(fig)
# CMD gallery from the saved PNGs is not publication quality; redo from tables
from chronos import isochrone,magfit,likelihood as lk
grid = isochrone.load()
ex = [c for c in ['NGC6397','NGC5904','NGC104','NGC288'] if np.any(t['cluster']==c)]
fig,axes = plt.subplots(1,len(ex),figsize=(3*len(ex),4.2),sharey=False)
for ax,cl in zip(np.atleast_1d(axes),ex):
    r = t[(t['cluster']==cl)&(t['bandset']=='gaia3')]
    if len(r)==0: continue
    r = r[0]
    cat = Table.read(os.path.join(catdir,cl+'_gaiaedr3_pmcut.fits'))
    A = lambda c: np.asarray(np.ma.filled(cat[c],np.nan),float)
    G,BP,RP = A('GMAG'),A('BP'),A('RP')
    ok = np.isfinite(G)&np.isfinite(BP)&np.isfinite(RP)&(G>=13.5)&(G<=19.5)
    ax.plot(BP[ok]-RP[ok],G[ok],'k.',ms=0.6,alpha=0.3)
    names = ['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG']
    iso = grid(10**r['logage'],r['metal'],names=names)
    R = lk.extcoef(grid._extdict,names)
    m = np.vstack([iso.data[n] for n in names]).T+r['distmod']+r['ext']*R
    lab = np.asarray(iso.data['LABEL'])
    for seg in [lab<=3,lab>=4]:
        ax.plot(m[seg,1]-m[seg,2],m[seg,0],'r-',lw=1)
    ax.set_ylim(19.6,13.4); ax.set_xlim(np.nanpercentile(BP[ok]-RP[ok],0.5)-0.1,np.nanpercentile(BP[ok]-RP[ok],99.5)+0.1)
    ax.set_xlabel(r'$G_{\rm BP}-G_{\rm RP}$'); ax.set_ylabel(r'$G$')
    ax.set_title('%s\n%.1f Gyr, [M/H]=%.2f, $A_V$=%.2f, $\\mu$=%.2f' % (cl,10**r['logage']/1e9,r['metal'],r['ext'],r['distmod']),fontsize=8)
fig.tight_layout(); fig.savefig(figdir+'/fig_gc_cmds.pdf'); fig.savefig(figdir+'/fig_gc_cmds.png',dpi=150)
print('figures in',figdir)
