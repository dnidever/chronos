#!/usr/bin/env python
"""
Leave-one-out test of the isochrone interpolation in metallicity and age.

Usage: leave_one_out.py OUTFILE

For each interior metallicity node j (at several old ages), the isochrone at
node j is rebuilt from nodes j-1 and j+1 with the same per-label resampling
and linear weights that FastInterp uses, and compared with the true node
isochrone in the Gaia (M_G, G-G_RP) plane.  Likewise for each interior age
node.  The interval left out is twice the grid spacing, so for an
interpolation error that grows with the square of the spacing the real error
(halfway between nodes) is about 1/4 of the value measured here; for a
linear error it is about 1/2.

The comparison, per phase: color difference (interpolated - true) at fixed
M_G along the MS below the turnoff, along the lower RGB (M_G from +2 to
-0.5), and the turnoff shift (bluest MS point) in M_G and color.  Results
are written to OUTFILE (FITS) and printed.
"""
import sys
import numpy as np
from astropy.table import Table
from chronos import isochrone


def phase_curves(fi, cube_ij, gi, ri):
    """
    Absolute G and G-RP along the MS and RGB of one resampled isochrone.

    Parameters
    ----------
    fi : FastInterp
       Interpolator (for the label offsets).
    cube_ij : numpy.ndarray, shape (npoints, ncolumns)
       Resampled values of one isochrone (one node, or a weighted mean).
    gi, ri : int
       Column indices of G and G_RP.

    Returns
    -------
    ms : tuple of numpy.ndarray
       (M_G, G-RP) of the main sequence (label 1).
    rgb : tuple of numpy.ndarray
       (M_G, G-RP) of the subgiant and red giant branches (labels 2-3).
    """
    def take(labels):
        """Rows of the given labels, in initial-mass order."""
        rows = np.concatenate([np.arange(*fi.offsets[l]) for l in labels if l in fi.offsets])
        g = cube_ij[rows, gi].astype(float)
        return g, g-cube_ij[rows, ri].astype(float)
    return take([1]), take([2, 3])


def compare(fi, true, interp, gi, ri):
    """
    Differences between an interpolated and a true isochrone.

    Parameters
    ----------
    fi : FastInterp
       Interpolator.
    true, interp : numpy.ndarray, shape (npoints, ncolumns)
       Resampled true and interpolated isochrones.
    gi, ri : int
       Column indices of G and G_RP.

    Returns
    -------
    res : dict
       dc_ms (median |color difference| on the MS within 3 mag below the
       turnoff, mag), dc_rgb (same on the lower RGB), dto_g and dto_c
       (turnoff shift in M_G and color, mag).
    """
    (gm_t, cm_t), (gr_t, cr_t) = phase_curves(fi, true, gi, ri)
    (gm_i, cm_i), (gr_i, cr_i) = phase_curves(fi, interp, gi, ri)
    kt, ki = np.argmin(cm_t), np.argmin(cm_i)          # turnoff = bluest MS point
    out = {'dto_g': gm_i[ki]-gm_t[kt], 'dto_c': cm_i[ki]-cm_t[kt]}
    # MS below the turnoff: color at fixed M_G (both monotonic there)
    sel = (gm_t > gm_t[kt]+0.3) & (gm_t < gm_t[kt]+3.0)
    # MS points below the turnoff have lower initial mass: indices up to ki
    o = np.argsort(gm_i[:ki+1])
    out['dc_ms'] = np.median(np.interp(gm_t[sel], gm_i[o], cm_i[o])-cm_t[sel]) if sel.sum() > 3 else np.nan
    sel = (gr_t < 2.0) & (gr_t > -0.5)
    o = np.argsort(gr_i)
    out['dc_rgb'] = np.median(np.interp(gr_t[sel], gr_i[o], cr_i[o])-cr_t[sel]) if sel.sum() > 3 else np.nan
    return out


if __name__ == '__main__':
    outfile = sys.argv[1]
    grid = isochrone.load()
    fi = grid.fast
    gi = fi.colindex['GAIAEDR3_GMAG']; ri = fi.colindex['GAIAEDR3_GRPMAG']
    rows = []
    ages = [k for k, la in enumerate(fi.logages) if 9.95 <= la <= 10.15]
    for i in ages:
        for j in range(1, len(fi.metals)-1):
            if not (fi.has[i, j-1].all() == fi.has[i, j].all() == fi.has[i, j+1].all()):
                pass
            interp = 0.5*(fi.cube[i, j-1]+fi.cube[i, j+1])
            r = compare(fi, fi.cube[i, j], interp, gi, ri)
            rows.append(('metal', fi.logages[i], fi.metals[j], r['dc_ms'], r['dc_rgb'], r['dto_g'], r['dto_c']))
    for j in range(len(fi.metals)):
        if fi.metals[j] > -0.5:
            continue
        for i in range(1, len(fi.logages)-1):
            if not (9.9 <= fi.logages[i] <= 10.1):
                continue
            interp = 0.5*(fi.cube[i-1, j]+fi.cube[i+1, j])
            r = compare(fi, fi.cube[i, j], interp, gi, ri)
            rows.append(('age', fi.logages[i], fi.metals[j], r['dc_ms'], r['dc_rgb'], r['dto_g'], r['dto_c']))
    t = Table(rows=rows, names=['kind', 'logage', 'metal', 'dc_ms', 'dc_rgb', 'dto_g', 'dto_c'])
    t.write(outfile, overwrite=True)
    for r in t:
        print('%-5s logage=%.2f [M/H]=%+.2f  MS dcolor=%+.4f  RGB dcolor=%+.4f  TO dG=%+.3f dcolor=%+.4f' % tuple(r))
