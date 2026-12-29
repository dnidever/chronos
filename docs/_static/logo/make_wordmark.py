#!/usr/bin/env python
"""Chronos wordmark (the logo uses iso_c_shapes.npz 8gyr_p02 -3 11.5 1.0) whose 'C' is a real PARSEC isochrone (MS -> turnoff ->
SGB -> RGB, Gaia G vs BP-RP), followed by 'hronos' in a serif font.
Usage: make_wordmark.py ISO.npz KEY BRIGHTCUT FAINTCUT WIDTH OUTBASE [TAG]"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
NAVY,GOLD = '#13233f','#e8b547'
npz,key = sys.argv[1],sys.argv[2]
bcut,fcut,wfac = map(float,sys.argv[3:6])
outbase = sys.argv[6]
tag = sys.argv[7] if len(sys.argv)>7 else None
c,m = np.load(npz)[key]
ok = (m<=fcut)&(m>=bcut)            # trim the faint MS and the RGB tip
c,m = c[ok],m[ok]
fig = plt.figure(figsize=(8,2.6))
ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,8); ax.set_ylim(0,2.6); ax.axis('off')
base,cap = 0.55,1.95                 # baseline and cap height (axis units)
# text first, to measure the cap height of the font
t = ax.text(1.35,base,'hronos',fontsize=96,family='serif',fontweight='bold',color=NAVY,va='baseline')
fig.canvas.draw()
bb = t.get_window_extent().transformed(ax.transData.inverted())
capheight = bb.y1-base              # height of the 'h' above the baseline
# isochrone C: magnitude -> height (bright at top), color -> width
y = base-0.03+(m.max()-m)/(m.max()-m.min())*(capheight+0.06)   # round letters overshoot slightly
w = wfac*capheight
x = 0.25+(c-c.min())/(c.max()-c.min())*w
ax.plot(x,y,color=GOLD,lw=15,solid_capstyle='round',solid_joinstyle='round')
t.set_x(x.max()+0.14)
if tag:
    ax.text(t.get_position()[0]+0.05,0.18,tag,fontsize=17,family='serif',color='#5a6b86',va='center')
# crop to the letters (the axes fill the figure, so set its limits and size)
fig.canvas.draw()
bb = t.get_window_extent().transformed(ax.transData.inverted())
x1 = bb.x1+0.1; y0 = (0.03 if tag else base-0.18); y1 = y.max()+0.18
ax.set_xlim(0.0,x1); ax.set_ylim(y0,y1)
fig.set_size_inches(x1, y1-y0)
for ext in ['png','svg']:
    fig.savefig(outbase+'.'+ext,dpi=200,transparent=True)
print('done',outbase)
