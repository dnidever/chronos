#!/usr/bin/env python
"""Chronos logo: a clock face holding a real PARSEC isochrone (12 Gyr,
[M/H]=-1.5, Gaia G vs BP-RP) from the main sequence through the turnoff to
the giant branch, with stars scattered along it.  Usage: make_logo.py ISO.npy OUTDIR"""
import sys,os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
c,m,lab = np.load(sys.argv[1]); outdir = sys.argv[2]
NAVY,GOLD,PALE = '#13233f','#e8b547','#f4e6c4'
# map the isochrone into the unit circle: color -> x, magnitude -> y (bright up)
x = (c-c.min())/(c.max()-c.min()); y = (m.max()-m)/(m.max()-m.min())
x = -0.42+0.95*x; y = -0.62+1.24*y
rng = np.random.default_rng(3)
def stars(n):
    """
    Random stars scattered along the isochrone, more on the lower main
    sequence (as the IMF puts them).

    Parameters
    ----------
    n : int
       Number of stars.

    Returns
    -------
    sx, sy : numpy.ndarray
       Positions in clock units.
    size : numpy.ndarray
       Marker sizes (points^2).
    """
    s = np.concatenate([[0],np.cumsum(np.hypot(np.diff(x),np.diff(y)))])
    w = np.exp(-3.5*y)+0.15; w /= w.sum()
    k = rng.choice(len(x),n,p=w)
    jit = 0.05
    return x[k]+jit*rng.standard_normal(n), y[k]+jit*rng.standard_normal(n), rng.uniform(4,22,n)
def face(ax,wordmark):
    """
    Draw the clock face with the isochrone and stars.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
       Axes to draw on (unit-circle coordinates).
    wordmark : bool
       Unused; kept for the call signature.
    """
    ax.add_patch(Circle((0,0),1.0,color=NAVY,zorder=0))
    ax.add_patch(Circle((0,0),0.92,fill=False,ec=GOLD,lw=2.2,zorder=1))
    for k in range(12):   # hour ticks
        a = np.deg2rad(90-30*k); r0 = 0.80 if k%3==0 else 0.85
        ax.plot([r0*np.cos(a),0.90*np.cos(a)],[r0*np.sin(a),0.90*np.sin(a)],color=PALE,
                lw=3 if k%3==0 else 1.4,solid_capstyle='round',zorder=2)
    sx,sy,ss = stars(170)
    ax.scatter(sx,sy,s=ss,color=PALE,alpha=0.75,lw=0,zorder=3)
    ax.plot(x,y,color=GOLD,lw=3.2,solid_capstyle='round',zorder=4)
    ax.scatter([0],[0],s=60,color=GOLD,zorder=5)   # clock center
    ax.set_xlim(-1.05,1.05); ax.set_ylim(-1.05,1.05); ax.set_aspect('equal'); ax.axis('off')
# square icon
fig = plt.figure(figsize=(4,4)); ax = fig.add_axes([0,0,1,1]); face(ax,False)
for ext in ['svg','png']:
    fig.savefig(os.path.join(outdir,'chronos_icon.'+ext),dpi=200,transparent=True)
plt.close(fig)
# icon + wordmark
fig = plt.figure(figsize=(9,3)); ax = fig.add_axes([0.0,0.0,0.333,1]); face(ax,True)
fig.text(0.36,0.52,'Chronos',fontsize=64,family='serif',color=NAVY,va='center',fontweight='bold')
fig.text(0.365,0.2,'isochrone fitting in magnitude space',fontsize=15,family='serif',color='#5a6b86',va='center')
for ext in ['svg','png']:
    fig.savefig(os.path.join(outdir,'chronos_logo.'+ext),dpi=200,transparent=True)
plt.close(fig)
print('done')
