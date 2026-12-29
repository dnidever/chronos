#!/usr/bin/env python
"""Convert MIST v1.2 DECam .iso.cmd files to a Chronos isochrone grid (FITS).

Usage: mist2grid.py MISTDIR OUTFILE [minlogage]
Columns follow the Chronos/PARSEC layout: AGE, LOGAGE, METAL (=[Fe/H]_init,
MIST is scaled-solar), MINI, INT_IMF, MASS, LOGTE, LOGL, LOGG, LABEL, DECAM_*MAG.
INT_IMF is taken from the PARSEC grid's INT_IMF(MINI) relation, so both grids
use the same IMF.  MIST phases map to PARSEC labels:
  -1 PMS->0, 0 MS->1, 2 RGB->3, 3 CHeB->4, 4 EAGB->7, 5 TPAGB->8, 6 postAGB->9
"""
import sys,glob
import numpy as np
from astropy.table import Table,vstack
from chronos import isochrone

mistdir,outfile = sys.argv[1],sys.argv[2]
minlogage = float(sys.argv[3]) if len(sys.argv)>3 else 8.5
PHASE = {-1:0,0:1,2:3,3:4,4:7,5:8,6:9}
BANDS = {'DECam_u':'DECAM_UMAG','DECam_g':'DECAM_GMAG','DECam_r':'DECAM_RMAG',
         'DECam_i':'DECAM_IMAG','DECam_z':'DECAM_ZMAG','DECam_Y':'DECAM_YMAG'}

# PARSEC INT_IMF(MINI): take the isochrone with the widest mass range
pg = isochrone.load()
best = max(range(len(pg._index)),key=lambda k: np.ptp(pg._data['MINI'][pg._index[k]]))
pi = pg._data[pg._index[best]]
o = np.argsort(pi['MINI'])
pm,pimf = np.asarray(pi['MINI'])[o],np.maximum.accumulate(np.asarray(pi['INT_IMF'])[o])
# extrapolate with the high-mass slope if needed
def intimf(m):
    """
    Integrated IMF at initial mass m, from the PARSEC grid's INT_IMF(MINI).

    Parameters
    ----------
    m : numpy.ndarray
       Initial masses (solar masses).

    Returns
    -------
    intimf : numpy.ndarray
       Integrated IMF (number per unit initial cluster mass), interpolated
       in the PARSEC relation and extrapolated linearly (slope of its last
       five points) above its last mass.
    """
    out = np.interp(m,pm,pimf)
    hi = m>pm[-1]
    if np.any(hi):
        slope = (pimf[-1]-pimf[-5])/(pm[-1]-pm[-5])
        out[hi] = pimf[-1]+slope*(m[hi]-pm[-1])
    return out

tabs = []
for f in sorted(glob.glob(mistdir+'/*.iso.cmd')):
    lines = open(f).read().splitlines()
    hdr = [l for l in lines if l.startswith('# EEP')][0][1:].split()
    rows = []
    for l in lines:
        if l.startswith('#') or not l.strip():
            continue
        rows.append(l.split())
    a = np.array(rows,float)
    t = Table(a,names=hdr)
    t = t[t['log10_isochrone_age_yr']>=minlogage-1e-6]
    if len(t)==0:
        continue
    out = Table()
    out['LOGAGE'] = np.round(t['log10_isochrone_age_yr'],4)
    out['AGE'] = 10**out['LOGAGE']
    out['METAL'] = np.round(t['[Fe/H]_init'],4)
    out['MINI'] = t['initial_mass']
    out['INT_IMF'] = intimf(np.asarray(t['initial_mass']))
    out['MASS'] = t['star_mass']
    out['LOGTE'] = t['log_Teff']
    out['LOGL'] = t['log_L']
    out['LOGG'] = t['log_g']
    out['LABEL'] = [PHASE.get(int(round(p)),9) for p in t['phase']]
    for k,v in BANDS.items():
        out[v] = t[k]
    tabs.append(out)
    print(f.split('/')[-1],len(out),np.unique(out['METAL']))
grid = vstack(tabs)
grid.write(outfile,overwrite=True)
print('wrote',outfile,len(grid),'rows; ages',len(np.unique(grid['AGE'])),'metals',np.unique(grid['METAL']))
