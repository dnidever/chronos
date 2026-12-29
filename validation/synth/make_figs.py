#!/usr/bin/env python
"""Paper figures from the synthetic tests.

Usage: make_figs.py OUTDIR_SINGLE OUTDIR_BINMODEL FIGDIR [MISMATCHDIR]
  fig_sims_resid.pdf : fit - truth vs truth, perfect-model cases, three band sets
  fig_sims_scatter.pdf : robust scatter and bias per parameter, band set and case
"""
import sys,glob,os
import numpy as np
from astropy.table import Table,vstack
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d1,d2,figdir = sys.argv[1:4]
os.makedirs(figdir,exist_ok=True)
def load(d):
    """
    Read all successful case results in a directory into one table.

    Parameters
    ----------
    d : str
       Directory of case*.fits files.

    Returns
    -------
    tab : astropy.table.Table or None
       Rows whose status starts with 'ok'; None if there are no files.
    """
    fs = sorted(glob.glob(d+'/case*.fits'))
    if not fs:
        return None
    tabs = []
    for f in fs:
        u = Table.read(f)
        for c in ['kind','bandset','status']:   # unify string widths before stacking
            u[c] = np.asarray(u[c]).astype(str).astype('U80')
        tabs.append(u)
    t = vstack(tabs)
    return t[np.char.startswith(np.asarray(t['status'],str),'ok')]
t1 = load(d1); t2 = load(d2)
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
    x = np.asarray(x); x = x[np.isfinite(x)]
    return 1.4826*np.median(np.abs(x-np.median(x))) if len(x) else np.nan

pars = ['logage','metal','ext','distmod']
labels = [r'$\log\tau$',r'[M/H]',r'$A_V$',r'$\mu$']
bsets = ['cmd2','gaia3','all5']
blab = {'cmd2':r'$G,G_{\rm RP}$','gaia3':'Gaia 3 bands','all5':'Gaia + 2MASS'}
colors = {'cmd2':'#1b6ca8','gaia3':'#e07b00','all5':'#2a9d55'}
marks = {'cmd2':'o','gaia3':'s','all5':'^'}

# Figure 1: residuals vs truth (perfect model)
fig,axes = plt.subplots(4,1,figsize=(4.5,9),sharex=False)
s = t1[t1['kind']=='perfect']
for ax,p,lab in zip(axes,pars,labels):
    for bs in bsets:
        u = s[s['bandset']==bs]
        ax.plot(u['true_'+p],u[p]-u['true_'+p],marks[bs],ms=3,color=colors[bs],
                alpha=0.7,label=blab[bs],mec='none')
    ax.axhline(0,color='k',lw=0.5)
    ax.set_xlabel('true '+lab); ax.set_ylabel(r'$\Delta$'+lab)
    lim = 5*max(mad(s[s['bandset']=='cmd2'][p]-s[s['bandset']=='cmd2']['true_'+p]),1e-3)
    ax.set_ylim(-lim,lim)
axes[0].legend(fontsize=7,loc='upper left',frameon=False)
fig.tight_layout()
fig.savefig(figdir+'/fig_sims_resid.pdf'); fig.savefig(figdir+'/fig_sims_resid.png',dpi=150)
plt.close(fig)

# Figure 2: robust scatter (bars) and bias (points) per parameter
cases = [('perfect',t1,'single-star model, no binaries'),
         ('binaries',t1,'30% binaries, single-star model'),
         ('binaries',t2,'30% binaries, binary model')]
fig,axes = plt.subplots(1,4,figsize=(10,3.2))
x = np.arange(len(cases))
w = 0.25
for ax,p,lab in zip(axes,pars,labels):
    for k,bs in enumerate(bsets):
        sc,bi = [],[]
        for kind,t,_ in cases:
            if t is None:
                sc.append(np.nan); bi.append(np.nan); continue
            u = t[(t['kind']==kind)&(t['bandset']==bs)]
            dd = u[p]-u['true_'+p]
            sc.append(mad(dd)); bi.append(np.median(dd) if len(dd) else np.nan)
        ax.bar(x+(k-1)*w,sc,w,color=colors[bs],label=blab[bs])
        ax.plot(x+(k-1)*w,np.abs(bi),'k_',ms=8,mew=1.5)
    ax.set_yscale('log'); ax.set_title(lab)
    ax.set_xticks(x); ax.set_xticklabels(['perfect','bin.\nno model','bin.\nmodel'],fontsize=8)
axes[0].set_ylabel('scatter (bars), |bias| (dashes)')
h,l = axes[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=3,fontsize=8,frameon=False)
fig.tight_layout(rect=(0,0,1,0.92))
fig.savefig(figdir+'/fig_sims_scatter.pdf'); fig.savefig(figdir+'/fig_sims_scatter.png',dpi=150)
plt.close(fig)

# Table for the paper
with open(figdir+'/tab_sims.txt','w') as f:
    f.write('# case bandset N  [bias scatter pullwidth] x (logage metal ext distmod)  fc-fctrue  fb-fbtrue\n')
    for name,t in [('single',t1),('binmodel',t2)]:
        if t is None: continue
        for kind in np.unique(t['kind']):
            for bs in bsets:
                u = t[(t['kind']==kind)&(t['bandset']==bs)]
                if len(u)==0: continue
                row = ['%-8s %-9s %-6s %4d' % (name,kind,bs,len(u))]
                for p in pars:
                    dd = u[p]-u['true_'+p]
                    row.append('%+.4f %.4f %.2f' % (np.median(dd),mad(dd),mad(dd/u[p+'err'])))
                row.append('%+.3f' % np.median(u['fcluster']-u['fc_true']))
                fb = np.nanmedian(u['fbinary']-u['binfrac']) if 'fbinary' in u.colnames else np.nan
                row.append('%+.3f' % fb)
                f.write('  '.join(row)+'\n')
print('figures in',figdir)

# Figure 3 (optional): model mismatch, MIST clusters fitted with PARSEC
if len(sys.argv)>4:
    tm = load(sys.argv[4])
    msets = [('cmd2',r'$g,i$'),('griz','$griz$'),('ugriz','$ugriz$')]
    fig,axes = plt.subplots(1,4,figsize=(10,3.0))
    for ax,p,lab in zip(axes,pars,labels):
        for k,(bs,bl) in enumerate(msets):
            u = tm[(tm['kind']=='mist2parsec')&(tm['bandset']==bs)]
            dd = u[p]-u['true_'+p]
            ax.errorbar(k,np.median(dd),yerr=mad(dd),fmt='o',color='k',capsize=3)
        c = tm[(tm['kind']=='mist2mist')]
        dd = c[p]-c['true_'+p]
        ax.errorbar(3,np.median(dd),yerr=mad(dd),fmt='s',color='0.5',capsize=3)
        ax.axhline(0,color='k',lw=0.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([b for _,b in msets]+['MIST\ncontrol'],fontsize=8)
        ax.set_title(r'$\Delta$'+lab)
    axes[0].set_ylabel('median bias, error bar = scatter')
    fig.tight_layout()
    fig.savefig(figdir+'/fig_mismatch.pdf'); fig.savefig(figdir+'/fig_mismatch.png',dpi=150)
    plt.close(fig)
    print('mismatch figure done')
