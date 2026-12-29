#!/usr/bin/env python
"""Chronos wordmark in which the 'C' is the clock-face icon: a navy clock
holding a C-shaped metal-rich PARSEC isochrone (8 Gyr, [M/H]=+0.2; giant
branch = top arm, turnoff = left side, main sequence = bottom arm) with
stars scattered along it, followed by 'hronos'.
Usage: make_clockmark.py iso_c_shapes.npz OUTBASE [TAGLINE]"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
NAVY,GOLD,PALE = '#13233f','#e8b547','#f4e6c4'
npz,outbase = sys.argv[1],sys.argv[2]
tag = sys.argv[3] if len(sys.argv)>3 else None
c,m = np.load(npz)['8gyr_p02']
ok = (m>=-3)&(m<=11.5)
c,m = c[ok],m[ok]
# isochrone in clock units (radius 1): a C that fills the face
xi = (c-c.min())/(c.max()-c.min()); yi = (m.max()-m)/(m.max()-m.min())
xi = -0.50+1.00*xi; yi = -0.58+1.16*yi
rng = np.random.default_rng(5)
w = np.exp(-3.0*(yi+0.58))+0.2; w /= w.sum()
k = rng.choice(len(xi),60,p=w)
sx = xi[k]+0.07*rng.standard_normal(60); sy = yi[k]+0.07*rng.standard_normal(60)
ss = rng.uniform(0.4,1.0,60)

fig = plt.figure(figsize=(8,2.6))
ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,8); ax.set_ylim(0,2.6); ax.axis('off')
base = 0.55
t = ax.text(2.0,base,'hronos',fontsize=96,family='serif',fontweight='bold',color=NAVY,va='baseline')
fig.canvas.draw()
bb = t.get_window_extent().transformed(ax.transData.inverted())
cap = bb.y1-base
R = 0.56*cap                       # clock slightly taller than the cap height, like a round letter
cx,cy = 0.15+R,base+cap/2
def P(x,y):
    """
    Convert clock coordinates (unit circle) to plot coordinates.

    Parameters
    ----------
    x, y : float or numpy.ndarray
       Position in units of the clock radius, relative to its center.

    Returns
    -------
    px, py : float or numpy.ndarray
       Position in plot coordinates.
    """
    return cx+R*x, cy+R*y
ax.add_patch(Circle((cx,cy),R,color=NAVY,zorder=0))
ax.add_patch(Circle((cx,cy),0.92*R,fill=False,ec=GOLD,lw=2.0,zorder=1))
for i in range(12):
    a = np.deg2rad(90-30*i); r0 = 0.78 if i%3==0 else 0.84
    x0,y0 = P(r0*np.cos(a),r0*np.sin(a)); x1,y1 = P(0.89*np.cos(a),0.89*np.sin(a))
    ax.plot([x0,x1],[y0,y1],color=PALE,lw=2.4 if i%3==0 else 1.1,solid_capstyle='round',zorder=2)
px,py = P(sx,sy)
ax.scatter(px,py,s=16*ss,color=PALE,alpha=0.8,lw=0,zorder=3)
qx,qy = P(xi,yi)
ax.plot(qx,qy,color=GOLD,lw=3.0,solid_capstyle='round',solid_joinstyle='round',zorder=4)
t.set_x(cx+R+0.10)
if tag:
    ax.text(cx+R+0.15,0.2,tag,fontsize=17,family='serif',color='#5a6b86',va='center')
fig.canvas.draw()
bb = t.get_window_extent().transformed(ax.transData.inverted())
x1 = bb.x1+0.1; y0 = 0.03 if tag else cy-R-0.08; y1 = cy+R+0.08
ax.set_xlim(0,x1); ax.set_ylim(y0,y1); fig.set_size_inches(x1,y1-y0)
for ext in ['png','svg']:
    fig.savefig(outbase+'.'+ext,dpi=200,transparent=True)
print('done',outbase)
