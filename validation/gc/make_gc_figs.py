#!/usr/bin/env python
"""GC paper figures.  Usage: make_gc_figs.py OUTDIR CATDIR FIGDIR
fig_gc_compare.pdf: fitted distance modulus vs Harris and BV21, A_V and [M/H] vs Harris
fig_gc_ridge.pdf  : ridge-line color residuals at the BV21 distance (needs OUTDIR/../ridge.fits)
fig_gc_cmds.pdf   : Hess diagrams of four example clusters with the best-fit isochrone
fig_magspace.pdf  : one cluster in (G, G_RP) magnitude space, raw and rotated 45 deg, with the model density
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
t['cluster'] = np.char.strip(np.asarray(t['cluster']).astype(str))
t['bandset'] = np.char.strip(np.asarray(t['bandset']).astype(str))
t['mu0_h'] = t['harris_dmodv']-3.1*t['harris_ebv']; t['av_h'] = 3.1*t['harris_ebv']
low = (t['harris_ebv']<0.3)&(t['cluster']!='NGC5139')
# --- comparison with Harris (2010) and Baumgardt & Vasiliev (2021) ---
here = os.path.dirname(os.path.abspath(__file__))
bvmu = {}
for l in open(os.path.join(here,'bv21_distances.txt')):
    if l.startswith('#'):
        continue
    q = l.split()
    bvmu[q[0]] = (5*np.log10(float(q[3])*1e3)-5, 5/np.log(10)*float(q[4])/float(q[3]))
t['mu_bv'] = [bvmu[c][0] if c in bvmu else np.nan for c in t['cluster']]
t['mu_bv_err'] = [bvmu[c][1] if c in bvmu else np.nan for c in t['cluster']]
OUTL = ['NGC288','NGC362','NGC1851','NGC2808','NGC6205','NGC6715']
fig,axes = plt.subplots(1,4,figsize=(13,3.4))
spec = [('distmod','mu0_h',r'$\Delta\mu_0$ (fit $-$ Harris)','Harris (2010) $\mu_0$'),
        ('distmod','mu_bv',r'$\Delta\mu_0$ (fit $-$ BV21)','Baumgardt & Vasiliev (2021) $\mu_0$'),
        ('ext','av_h',r'$\Delta A_V$ (fit $-$ Harris)','Harris (2010) $A_V=3.1\,E(B-V)$'),
        ('metal','harris_feh',r'[M/H]$_{\rm fit}-$[Fe/H]','Harris (2010) [Fe/H]')]
sty = {'cmd2':dict(marker='o',mfc='none',color='#1b6ca8',label=r'$G,G_{\rm RP}$'),
       'gaia3':dict(marker='s',color='#e07b00',label=r'$G,G_{\rm BP},G_{\rm RP}$')}
for ax,(p,h,ylab,xlab) in zip(axes,spec):
    for bs in ['cmd2','gaia3']:
        u = t[low&(t['bandset']==bs)&np.isfinite(t[h])]
        ax.errorbar(u[h],u[p]-u[h],yerr=u[p+'err'],ls='none',ms=4,**sty[bs])
        if bs=='gaia3':
            o = np.isin(u['cluster'],OUTL)
            ax.plot(u[h][o],(u[p]-u[h])[o],'k+',ms=9,mew=1.0,ls='none',
                    label='outliers' if p=='distmod' and h=='mu_bv' else None)
    ax.axhline(0,color='k',lw=0.5)
    if p=='metal':
        ax.axhline(0.21,color='gray',lw=0.8,ls='--')   # Salaris et al. (1993), [alpha/Fe]=+0.3
    ax.set_xlabel(xlab,fontsize=9); ax.set_ylabel(ylab,fontsize=9)
axes[0].legend(fontsize=7,frameon=False)
axes[1].legend(fontsize=7,frameon=False,loc='upper left')
fig.tight_layout(); fig.savefig(figdir+'/fig_gc_compare.pdf'); fig.savefig(figdir+'/fig_gc_compare.png',dpi=150)
plt.close(fig)

# --- ridge-line residuals at the BV21 distance (from diag_ridge.py) ---
ridgefile = os.path.join(outdir,'..','ridge.fits')
if os.path.exists(ridgefile):
    rt = Table.read(ridgefile)
    fig,axes = plt.subplots(1,2,figsize=(9,3.6),sharey=True)
    for ax,(c,lab) in zip(axes,[('gr',r'$G-G_{\rm RP}$'),('br',r'$G_{\rm BP}-G_{\rm RP}$')]):
        for cl in np.unique(rt['cluster']):
            s1 = rt[(rt['cluster']==cl)&(rt['fit']=='fixed')]
            s1 = s1[np.argsort(s1['mg'])]
            d = 1000*(s1[c+'_obs']-s1[c+'_mod'])
            # drop bins that jump from their neighbors (red HB stars caught in RGB bins)
            if len(d) > 2:
                nb = np.array([np.median(d[max(k-2, 0):k+3]) for k in range(len(d))])
                ok = np.abs(d-nb) < 30
                s1, d = s1[ok], d[ok]
            if cl in OUTL:
                ax.plot(d,s1['mg'],'-',lw=1.3,label=cl.replace('NGC','NGC '))
            else:
                ax.plot(d,s1['mg'],'-',color='0.75',lw=0.8,zorder=0)
        ax.axvline(0,color='k',lw=0.5)
        ax.set_xlim(-130,80); ax.set_xlabel(r'observed $-$ model '+lab+' (mmag)')
    axes[0].set_ylim(6,-3); axes[0].set_ylabel(r'$M_G$')
    axes[1].legend(fontsize=7,frameon=False,loc='lower left')
    fig.tight_layout(); fig.savefig(figdir+'/fig_gc_ridge.pdf'); fig.savefig(figdir+'/fig_gc_ridge.png',dpi=150)
    plt.close(fig)
# CMD gallery from the saved PNGs is not publication quality; redo from tables
from chronos import isochrone,magfit,likelihood as lk
grid = isochrone.load()
ex = [c for c in ['NGC6397','NGC5904','NGC104','NGC288'] if np.any(t['cluster']==c)]
harris = Table.read(os.path.join(os.path.dirname(os.path.abspath(__file__)),'harris_mwgc.fits'),1)
hid = np.char.upper(np.char.replace(np.char.strip(np.asarray(harris['ID']).astype(str)),' ','')).astype(str)
from matplotlib.colors import LogNorm
def hess_hybrid(ax,x,y,xb,yb,thresh=4,ms=1.2):
    """
    Hybrid Hess diagram: a raster image where bins are dense, dots elsewhere.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
       Axes to draw on.
    x, y : numpy.ndarray
       Coordinates of the stars (e.g., color and magnitude).
    xb, yb : numpy.ndarray
       Bin edges in x and y.
    thresh : int, optional
       Bins with at least this many stars are drawn in the image (log
       stretch); stars in sparser bins are drawn as dots.  Default 4.
    ms : float, optional
       Dot size.  Default 1.2.

    Returns
    -------
    H : numpy.ndarray, shape (len(xb)-1, len(yb)-1)
       Star counts per bin.
    """
    H,_,_ = np.histogram2d(x,y,bins=[xb,yb])
    img = np.where(H>=thresh,H,np.nan)
    cmap = plt.get_cmap('gray_r').copy(); cmap.set_bad('white',0)
    ax.imshow(img.T,origin='lower',extent=[xb[0],xb[-1],yb[0],yb[-1]],aspect='auto',
              cmap=cmap,norm=LogNorm(vmin=thresh*0.5,vmax=max(np.nanmax(H),thresh+1)),
              interpolation='nearest',rasterized=True)
    ix = np.clip(np.digitize(x,xb)-1,0,len(xb)-2); iy = np.clip(np.digitize(y,yb)-1,0,len(yb)-2)
    inside = (x>=xb[0])&(x<=xb[-1])&(y>=yb[0])&(y<=yb[-1])
    sparse = inside&(H[ix,iy]<thresh)
    ax.plot(x[sparse],y[sparse],'.',color='0.35',ms=ms,mew=0,rasterized=True)
    return H
fig,axes = plt.subplots(1,len(ex),figsize=(3*len(ex),4.2),sharey=False)
for ax,cl in zip(np.atleast_1d(axes),ex):
    r = t[(t['cluster']==cl)&(t['bandset']=='gaia3')]
    if len(r)==0: continue
    r = r[0]
    cat = Table.read(os.path.join(catdir,cl+'_gaiaedr3_pmcut.fits'))
    A = lambda c: np.asarray(np.ma.filled(cat[c],np.nan),float)
    G,BP,RP = A('GMAG'),A('BP'),A('RP')
    # same stars as the fit: outside one half-light radius, 13.5 <= G <= 19.5
    h = harris[hid==cl.upper()][0]
    ra0,dec0 = h['RA']*15.0,h['DEC']
    rh = h['RH'] if h['RH']<1e5 else 1.0
    rad = 60*np.hypot((A('RA')-ra0)*np.cos(np.deg2rad(dec0)),A('DEC')-dec0)
    ok = np.isfinite(G)&np.isfinite(BP)&np.isfinite(RP)&(G>=13.5)&(G<=19.5)&(rad>=rh)
    col = BP[ok]-RP[ok]
    xlo,xhi = np.nanpercentile(col,0.5)-0.1,np.nanpercentile(col,99.5)+0.1
    # Hess diagram: fine bins, log stretch, drawn as one raster image
    xb = np.arange(xlo,xhi+0.01,0.01); yb = np.arange(13.4,19.61,0.02)
    hess_hybrid(ax,col,G[ok],xb,yb)
    names = ['GAIAEDR3_GMAG','GAIAEDR3_GBPMAG','GAIAEDR3_GRPMAG']
    iso = grid(10**r['logage'],r['metal'],names=names)
    R = lk.extcoef(grid._extdict,names)
    m = np.vstack([iso.data[n] for n in names]).T+r['distmod']+r['ext']*R
    lab = np.asarray(iso.data['LABEL'])
    for seg in [lab<=3,lab>=4]:
        ax.plot(m[seg,1]-m[seg,2],m[seg,0],'r-',lw=0.8)
    ax.set_ylim(19.6,13.4); ax.set_xlim(xlo,xhi)
    ax.set_xlabel(r'$G_{\rm BP}-G_{\rm RP}$'); ax.set_ylabel(r'$G$')
    ax.set_title('%s\n%.1f Gyr, [M/H]=%.2f, $A_V$=%.2f, $\\mu$=%.2f' % (cl,10**r['logage']/1e9,r['metal'],r['ext'],r['distmod']),fontsize=8)
fig.tight_layout(); fig.savefig(figdir+'/fig_gc_cmds.pdf',dpi=300); fig.savefig(figdir+'/fig_gc_cmds.png',dpi=150)

# Magnitude-space figure: NGC 5904 in (G, G_RP).  The sequence lies along the
# diagonal of the magnitude-magnitude plane; rotating by 45 deg gives
# u = (G - G_RP)/sqrt2 (a color) and v = (G + G_RP)/sqrt2 (a mean magnitude),
# so the diagram looks like a CMD.  Third panel: the model the likelihood uses
# (IMF-weighted dense isochrone, selection, typical errors), same rotation.
cl = 'NGC5904'
r = t[(t['cluster']==cl)&(t['bandset']=='gaia3')][0]
cat = Table.read(os.path.join(catdir,cl+'_gaiaedr3_pmcut.fits'))
A = lambda c: np.asarray(np.ma.filled(cat[c],np.nan),float)
G,BP,RP,GE,RPE = A('GMAG'),A('BP'),A('RP'),A('GERR'),A('RPERR')
h = harris[hid==cl.upper()][0]
rad = 60*np.hypot((A('RA')-h['RA']*15)*np.cos(np.deg2rad(h['DEC'])),A('DEC')-h['DEC'])
ok = np.isfinite(G)&np.isfinite(BP)&np.isfinite(RP)&(G>=13.5)&(G<=19.5)&(rad>=h['RH'])
G,RP,GE,RPE = G[ok],RP[ok],GE[ok],RPE[ok]
s2 = np.sqrt(2)
u,v = (G-RP)/s2,(G+RP)/s2
names = ['GAIAEDR3_GMAG','GAIAEDR3_GRPMAG']
iso = grid(10**r['logage'],r['metal'],names=names)
R = lk.extcoef(grid._extdict,names)
m = np.vstack([iso.data[n] for n in names]).T+r['distmod']+r['ext']*R
lab = np.asarray(iso.data['LABEL'])
dphot,dwt,dlab = lk.dense_isochrone(iso,names,dmag=0.01)
dphot = dphot+r['distmod']+r['ext']*R
sel = (dphot[:,0]>=13.5)&(dphot[:,0]<=19.5)
fig,axes = plt.subplots(1,3,figsize=(12,4.6))
fig.subplots_adjust(left=0.06,right=0.98,bottom=0.13,top=0.85,wspace=0.38)
ax = axes[0]
xb = np.arange(12.4,19.21,0.02); yb = np.arange(13.4,19.61,0.02)
hess_hybrid(ax,RP,G,xb,yb)
for seg in [lab<=3,lab>=4]:
    ax.plot(m[seg,1],m[seg,0],'r-',lw=0.8)
ax.plot([12,20],[12,20],':',color='0.6',lw=0.6)
ax.set_xlim(19.2,12.4); ax.set_ylim(19.6,13.4)
ax.set_xlabel(r'$G_{\rm RP}$'); ax.set_ylabel(r'$G$'); ax.set_title('(a) magnitude--magnitude',fontsize=9)
ax.set_aspect('equal',adjustable='box')
# (b) panel (a) itself rotated 45 deg counterclockwise, axes and all.
# Plot coordinates are (-G_RP, -G) so brighter is up/right; the rotation
# then turns the G = G_RP diagonal vertical.
from matplotlib.transforms import Affine2D
from mpl_toolkits.axisartist import floating_axes
from mpl_toolkits.axisartist.grid_finder import MaxNLocator
def negfmt(direction,factor,values):
    """
    Tick-label formatter for the rotated axes, which are plotted in negated
    magnitudes (so brighter is up); it shows the magnitudes themselves.

    Parameters
    ----------
    direction : str
       Axis direction (required by axisartist, unused).
    factor : float
       Scale factor (required by axisartist, unused).
    values : list of float
       Tick positions in negated magnitudes.

    Returns
    -------
    labels : list of str
       Tick labels.
    """
    return ['%g' % (-v) for v in values]
ext = (-19.2,-12.4,-19.6,-13.4)
tr = Affine2D().rotate_deg(45)
gh = floating_axes.GridHelperCurveLinear(tr,extremes=ext,grid_locator1=MaxNLocator(5),
                                         grid_locator2=MaxNLocator(5),
                                         tick_formatter1=negfmt,tick_formatter2=negfmt)
pos = axes[1].get_position(); axes[1].remove()
axr = fig.add_axes(pos,axes_class=floating_axes.FloatingAxes,grid_helper=gh)
axr.set_aspect(1)
aux = axr.get_aux_axes(tr)
aux.patch = axr.patch      # clip everything to the rotated frame
axr.patch.zorder = 0.9
xb2 = np.arange(ext[0],ext[1]+0.001,0.02); yb2 = np.arange(ext[2],ext[3]+0.001,0.02)
H2,_,_ = np.histogram2d(-RP,-G,bins=[xb2,yb2])
cmap2 = plt.get_cmap('gray_r').copy(); cmap2.set_bad('white',0)
aux.pcolormesh(xb2,yb2,np.where(H2>=4,H2,np.nan).T,cmap=cmap2,
               norm=LogNorm(vmin=2,vmax=max(H2.max(),5)),rasterized=True,shading='flat')
ix = np.clip(np.digitize(-RP,xb2)-1,0,len(xb2)-2); iy = np.clip(np.digitize(-G,yb2)-1,0,len(yb2)-2)
inb = (-RP>=ext[0])&(-RP<=ext[1])&(-G>=ext[2])&(-G<=ext[3])
sp = inb&(H2[ix,iy]<4)
aux.plot(-RP[sp],-G[sp],'.',color='0.35',ms=1.2,mew=0,rasterized=True)
for seg in [lab<=3,lab>=4]:
    aux.plot(-m[seg,1],-m[seg,0],'r-',lw=0.8)
aux.plot([-20,-12],[-20,-12],':',color='0.6',lw=0.6)
axr.axis['bottom'].label.set_text(r'$G_{\rm RP}$')
axr.axis['left'].label.set_text(r'$G$')
axr.axis['top'].major_ticklabels.set_visible(False)
axr.axis['right'].major_ticklabels.set_visible(False)
axr.set_title('(b) panel (a) rotated 45$^\circ$ counterclockwise',fontsize=9,pad=18)
ub = np.arange(0.05,0.85,0.01); vb = np.arange(18.4,27.0,0.04)
ax = axes[2]
# model density: draw stars from the IMF-weighted samples, add errors that
# follow the data's error-magnitude relation, apply the G limits
rng = np.random.default_rng(1)
pw = dwt/np.sum(dwt)
k = rng.choice(len(pw),400000,p=pw)
mm = dphot[k].copy()
order = np.argsort(G); gs = G[order]
def errof(e,g):
    """
    Uncertainty as a function of G magnitude, from the data.

    Parameters
    ----------
    e : numpy.ndarray
       Uncertainties (mag) of the data stars in one band.
    g : numpy.ndarray
       G magnitudes at which to evaluate.

    Returns
    -------
    sigma : numpy.ndarray
       Median uncertainty in 0.25-mag bins of G, interpolated to g, with a
       0.01 mag floor added in quadrature.
    """
    eb = np.array([np.median(e[order][(gs>=a)&(gs<a+0.25)]) if np.sum((gs>=a)&(gs<a+0.25))>5 else np.nan for a in np.arange(13.5,19.5,0.25)])
    cen = np.arange(13.5,19.5,0.25)+0.125; good = np.isfinite(eb)
    return np.sqrt(np.interp(g,cen[good],eb[good])**2+0.01**2)
mm[:,0] += errof(GE,mm[:,0])*rng.standard_normal(len(mm))
mm[:,1] += errof(RPE,mm[:,0])*rng.standard_normal(len(mm))
keep = (mm[:,0]>=13.5)&(mm[:,0]<=19.5)
du,dv = (mm[keep,0]-mm[keep,1])/s2,(mm[keep,0]+mm[keep,1])/s2
Hm,_,_ = np.histogram2d(du,dv,bins=[ub,vb])
ax.imshow(np.where(Hm>0,Hm,np.nan).T,origin='lower',extent=[ub[0],ub[-1],vb[0],vb[-1]],aspect='auto',
          cmap='gray_r',norm=LogNorm(vmin=0.8,vmax=Hm.max()),interpolation='nearest',rasterized=True)
ax.set_xlim(0.05,0.85); ax.set_ylim(27.0,18.4)
ax.set_ylabel(r'$(G+G_{\rm RP})/\sqrt{2}$')
ax.set_xlabel(r'$(G-G_{\rm RP})/\sqrt{2}$'); ax.set_title('(c) model density (IMF-weighted)',fontsize=9)
fig.suptitle('%s: %.1f Gyr, [M/H]=%.2f, $A_V$=%.2f, $\\mu$=%.2f' % (cl,10**r['logage']/1e9,r['metal'],r['ext'],r['distmod']),fontsize=9)
fig.savefig(figdir+'/fig_magspace.pdf',dpi=300); fig.savefig(figdir+'/fig_magspace.png',dpi=150)
plt.close(fig)
print('figures in',figdir)
