#!/usr/bin/env python
"""
Convert BaSTI-IAC and MIST isochrones to the Chronos grid format.

Chronos reads a single FITS table of isochrones (like ``parsec_grid.fits.gz``)
with one row per isochrone point and at least these columns:

``MH``, ``LOGAGE``, ``MINI``, ``INT_IMF``, ``MASS``, ``LOGL``, ``LOGTE``,
``LOGG``, ``LABEL`` and the photometric columns (here ``GAIAEDR3_GMAG``,
``GAIAEDR3_GBPMAG`` and ``GAIAEDR3_GRPMAG``, so the extinction coefficients
in ``chronos/data/extinctions.txt`` apply unchanged).

``LABEL`` follows the PARSEC convention: 0 pre-main sequence, 1 main
sequence, 2 subgiant branch, 3 red giant branch, 4 core He burning,
7 early AGB, 8 thermally pulsing AGB, 9 post-AGB.  BaSTI files have no phase
column, so the labels come from the shape of the isochrone (see
:func:`label_isochrone`).  MIST files have a ``phase`` column, which is
mapped onto the PARSEC labels; the subgiant branch is split off the same way
as for BaSTI.

``INT_IMF`` is the Kroupa (2001) IMF integrated in number from 0.01 Msun up
to MINI, normalized to 1 Msun of stars formed between 0.01 and 120 Msun.
Only differences of INT_IMF along an isochrone enter the likelihood.

Usage
-----
::

    python convert_models.py basti DIR_OF_TARBALLS OUT.fits.gz
    python convert_models.py mist  MIST_TARBALL.txz OUT.fits.gz
    python convert_models.py mist  'mist25/x/*afe_p4_vvcrit0.4*' OUT.fits.gz

Ages are taken on a regular grid in log age (``--logage0``, ``--logage1``,
``--dlogage``; default 9.0 to 10.2 in steps of 0.04 dex), snapped to the
nearest age the model set provides.
"""

import os
import sys
import re
import io
import glob
import tarfile
import argparse
import numpy as np
from astropy.table import Table, vstack

# Solar values used for log g
LOGG_SUN = 4.438
LOGTE_SUN = np.log10(5772.0)

# Output photometric column names (match chronos/data/extinctions.txt)
GAIA_COLS = ['GAIAEDR3_GMAG', 'GAIAEDR3_GBPMAG', 'GAIAEDR3_GRPMAG']


def kroupa_cumnum(m):
    """
    Cumulative number of stars of the Kroupa (2001) IMF from 0.01 Msun to m.

    The IMF is xi(m) ~ m^-0.3 (0.01-0.08), m^-1.3 (0.08-0.5) and m^-2.3
    (above 0.5), continuous at the break masses, with an arbitrary
    normalization (see :func:`kroupa_int_imf` for the normalized version).

    Parameters
    ----------
    m : float or numpy.ndarray
       Initial mass in Msun.

    Returns
    -------
    numpy.ndarray
       Unnormalized cumulative number of stars below ``m``.
    """
    m = np.atleast_1d(np.asarray(m, float))
    breaks = [0.01, 0.08, 0.5, np.inf]
    slopes = [0.3, 1.3, 2.3]
    # continuity constants: xi = k_i m^-a_i
    k = [1.0]
    for i in range(1, 3):
        k.append(k[i-1]*breaks[i]**(slopes[i]-slopes[i-1]))
    out = np.zeros_like(m)
    for i in range(3):
        lo, hi = breaks[i], breaks[i+1]
        mm = np.clip(m, lo, hi)
        a = slopes[i]
        out += k[i]*(mm**(1-a)-lo**(1-a))/(1-a)
    return out


def kroupa_int_imf(m, mmax=120.0):
    """
    Kroupa (2001) IMF integrated in number up to m, per Msun formed.

    Parameters
    ----------
    m : float or numpy.ndarray
       Initial mass in Msun.
    mmax : float, optional
       Upper mass limit of the IMF for the mass normalization.  Default 120.

    Returns
    -------
    numpy.ndarray
       Number of stars between 0.01 Msun and ``m`` per Msun of stars formed
       between 0.01 Msun and ``mmax``.
    """
    # total mass formed, by a fine numerical integral of m*dN
    mg = np.logspace(-2, np.log10(mmax), 20001)
    n = kroupa_cumnum(mg)
    mtot = np.sum(0.5*(mg[1:]+mg[:-1])*np.diff(n))
    return kroupa_cumnum(m)/mtot


def label_isochrone(logl, logte, label=None, dte_sgb=0.05):
    """
    Assign PARSEC-style evolutionary labels from the shape of an isochrone.

    The points must be ordered by initial mass.  The rules are:

    * main sequence (1): up to the turnoff, the hottest point before the
      red giant branch tip;
    * subgiant branch (2): after the turnoff until log Teff has dropped by
      ``dte_sgb`` below the turnoff value;
    * red giant branch (3): from there to the tip, the point just before
      the first drop in log L of more than 0.5 dex (the jump to the zero-age
      horizontal branch);
    * core He burning (4): from the ZAHB until log L exceeds the ZAHB
      luminosity by 0.6 dex;
    * early AGB (7): the rest.

    Points between the tip and the end of the fall (BaSTI's interpolated
    bridge to the ZAHB) get label -1, for the caller to drop.  If no such
    fall is found (isochrones that stop at the tip), everything after the
    subgiant branch is labeled 3.

    Parameters
    ----------
    logl, logte : numpy.ndarray
       log10(L/Lsun) and log10(Teff/K) of the points, ordered by initial mass.
    label : numpy.ndarray, optional
       Existing labels.  If given, only points with label 1-3 are relabeled
       into 1/2/3 (used for MIST, whose phases mark the He burning and AGB
       points already).
    dte_sgb : float, optional
       Drop in log Teff below the turnoff that ends the subgiant branch.
       Default 0.05 dex.

    Returns
    -------
    numpy.ndarray of int
       Labels.
    """
    n = len(logl)
    out = np.full(n, 3, int) if label is None else np.array(label, int)
    if label is None:
        # The tip is the start of the first monotonic fall in log L of more
        # than 0.5 dex.  BaSTI bridges tip and ZAHB with a few interpolated
        # points; those (between tip and the end of the fall) get label -1
        # and are dropped by the caller.
        itip, izahb = n-1, None
        dl = np.diff(logl)
        i = 0
        while i < n-1:
            if dl[i] < 0:
                j = i
                while j < n-1 and dl[j] < 0:
                    j += 1
                if logl[i]-logl[j] > 0.5:
                    itip, izahb = i, j
                    break
                i = j
            else:
                i += 1
        if izahb is not None:
            out[itip+1:izahb] = -1
            lz = logl[izahb]
            post = np.arange(izahb, n)
            out[post] = np.where(logl[post] > lz+0.6, 7, 4)
        rgbend = itip
    else:
        sel = np.where((out >= 1) & (out <= 3))[0]
        rgbend = sel.max() if len(sel) else n-1
    # turnoff: hottest point before the tip, past the lower main sequence
    seg = np.arange(0, rgbend+1)
    ito = seg[np.argmax(logte[seg])]
    out[:ito+1] = 1
    after = np.arange(ito+1, rgbend+1)
    if len(after):
        cool = after[logte[after] < logte[ito]-dte_sgb]
        iend = cool[0] if len(cool) else rgbend+1
        out[ito+1:iend] = 2
        out[iend:rgbend+1] = 3
    return out


def finish_table(mini, mass, logl, logte, label, mags, mh, logage):
    """
    Build one isochrone in the Chronos column format.

    Parameters
    ----------
    mini, mass : numpy.ndarray
       Initial and present mass (Msun).
    logl, logte : numpy.ndarray
       log10(L/Lsun) and log10(Teff/K).
    label : numpy.ndarray of int
       PARSEC-style labels.
    mags : list of numpy.ndarray
       Absolute G, G_BP and G_RP magnitudes.
    mh : float
       Global metallicity [M/H] of the isochrone.
    logage : float
       log10(age/yr).

    Returns
    -------
    astropy.table.Table
    """
    t = Table()
    n = len(mini)
    t['MH'] = np.full(n, mh)
    t['LOGAGE'] = np.full(n, logage)
    t['MINI'] = mini
    t['INT_IMF'] = kroupa_int_imf(mini)
    t['MASS'] = mass
    t['LOGL'] = logl
    t['LOGTE'] = logte
    t['LOGG'] = LOGG_SUN+np.log10(mass)+4*(logte-LOGTE_SUN)-logl
    t['LABEL'] = label.astype(np.int16)
    for c, m in zip(GAIA_COLS, mags):
        t[c] = m
    return t


def target_ages(args):
    """
    Regular log-age grid requested on the command line.

    Parameters
    ----------
    args : argparse.Namespace
       Parsed arguments with logage0, logage1 and dlogage.

    Returns
    -------
    numpy.ndarray
       Requested log10(age/yr) values.
    """
    return np.arange(args.logage0, args.logage1+1e-6, args.dlogage)


def snap(want, have):
    """
    Nearest available value for each wanted value, without duplicates.

    Parameters
    ----------
    want, have : numpy.ndarray
       Wanted and available values.

    Returns
    -------
    numpy.ndarray
       Unique nearest available values, sorted.
    """
    have = np.asarray(have)
    return np.unique([have[np.argmin(np.abs(have-w))] for w in want])


def read_basti(tardir, args):
    """
    Read BaSTI-IAC Gaia (E)DR3 isochrone tarballs, one per metallicity.

    Parameters
    ----------
    tardir : str
       Directory with the ``*.isc_gaia-edr3.tar.gz`` files of one model set.
    args : argparse.Namespace
       Age grid options.

    Returns
    -------
    astropy.table.Table
       All isochrones in the Chronos format.
    """
    tabs = []
    tfiles = sorted(glob.glob(os.path.join(tardir, '*.tar.gz')))

    def ages_of(members):
        """log10(age/yr) from the leading age in Myr of each file name."""
        return np.array([np.log10(float(re.match(r'(\d+)z', os.path.basename(m.name)).group(1))*1e6)
                         for m in members])

    # Ages offered at every metallicity (the sets differ slightly), then the
    # requested grid snapped to those, so the grid is a full rectangle.
    common = None
    for tf in tfiles:
        with tarfile.open(tf) as tar:
            la = set(np.round(ages_of([m for m in tar.getmembers() if m.isfile()]), 6))
        common = la if common is None else common & la
    keep = set(np.round(snap(target_ages(args), np.array(sorted(common))), 6))
    for tf in tfiles:
        with tarfile.open(tf) as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            la = np.round(ages_of(members), 6)
            mh0 = None
            for m, a in sorted(zip(members, la), key=lambda x: x[1]):
                if a not in keep:
                    continue
                txt = tar.extractfile(m).read().decode()
                # one [M/H] per tarball (headers can differ in the last digit)
                if mh0 is None:
                    mh0 = float(re.search(r'\[M/H\]\s*=\s*([-+.\d]+)', txt).group(1))
                d = np.loadtxt(io.StringIO(txt), comments='#')
                mini, mass, logl, logte, g, bp, rp = d.T
                lab = label_isochrone(logl, logte)
                k = lab >= 0          # drop the tip-to-ZAHB bridge
                tabs.append(finish_table(mini[k], mass[k], logl[k], logte[k], lab[k],
                                         [g[k], bp[k], rp[k]], round(mh0, 3), round(a, 4)))
        print(tf, len(tabs))
    return vstack(tabs)


# MIST phase -> PARSEC label (subgiant split done afterwards)
MIST_PHASE = {-1: 0, 0: 1, 2: 3, 3: 4, 4: 7, 5: 8, 6: 9, 9: 9}


def salaris_mh(feh, afe):
    """
    Global metallicity of an alpha-enhanced mixture (Salaris et al. 1993).

    Parameters
    ----------
    feh, afe : float
       [Fe/H] and [alpha/Fe].

    Returns
    -------
    float
       [M/H] = [Fe/H] + log10(0.694*10**[alpha/Fe] + 0.306).
    """
    return feh+np.log10(0.694*10**afe+0.306)


def _mist_sources(src):
    """
    Yield (name, text) for every MIST isochrone file in a tarball or glob.

    Parameters
    ----------
    src : str
       A ``.txz``/``.tar.gz`` tarball of ``.iso.cmd`` files (MIST v1.2), or a
       glob pattern of extracted files (MIST v2.5 ``*.iso.UBVRIplus``).

    Yields
    ------
    name : str
       File name.
    text : str
       File contents.
    """
    if os.path.isfile(src) and tarfile.is_tarfile(src):
        with tarfile.open(src) as tar:
            for m in tar.getmembers():
                if m.isfile() and m.name.endswith('.iso.cmd'):
                    yield m.name, tar.extractfile(m).read().decode()
    else:
        for f in sorted(glob.glob(src)):
            with open(f) as fh:
                yield f, fh.read()


def read_mist(src, args, bands=('Gaia_G_EDR3', 'Gaia_BP_EDR3', 'Gaia_RP_EDR3')):
    """
    Read MIST isochrone files with Gaia EDR3 photometry.

    Works for the MIST v1.2 UBVRIplus tarball (solar-scaled) and for
    extracted MIST v2.5 UBVRIplus files (which also come alpha-enhanced).

    Parameters
    ----------
    src : str
       Tarball path or glob pattern (see :func:`_mist_sources`).
    args : argparse.Namespace
       Age grid options.
    bands : tuple of str, optional
       MIST column names of G, G_BP and G_RP.

    Returns
    -------
    astropy.table.Table
       All isochrones in the Chronos format.  [M/H] is the initial [Fe/H]
       plus the Salaris et al. (1993) term for the file's [alpha/Fe] (zero for
       v1.2).
    """
    tabs = []
    for name, txt in _mist_sources(src):
        lines = txt.splitlines()
        # [a/Fe] from the "Yinit Zinit [Fe/H] [a/Fe] v/vcrit" header block
        afe = 0.0
        for i, l in enumerate(lines):
            if '[a/Fe]' in l and i+1 < len(lines):
                afe = float(lines[i+1].lstrip('#').split()[3])
                break
        # header line with column names precedes each age block
        hdr = [l for l in lines if l.startswith('# EEP')][0].lstrip('#').split()
        ci = {c: i for i, c in enumerate(hdr)}
        rows = np.array([l.split() for l in lines
                         if l.strip() and not l.startswith('#') and len(l.split()) == len(hdr)], float)
        la_all = np.round(rows[:, ci['log10_isochrone_age_yr']], 4)
        keep = snap(target_ages(args), np.unique(la_all))
        mh = salaris_mh(rows[0, ci['[Fe/H]_init']], afe)
        for a in keep:
            r = rows[la_all == a]
            r = r[np.argsort(r[:, ci['initial_mass']], kind='stable')]
            phase = r[:, ci['phase']].astype(int)
            lab = np.array([MIST_PHASE.get(p, 9) for p in phase])
            logl, logte = r[:, ci['log_L']], r[:, ci['log_Teff']]
            lab = label_isochrone(logl, logte, label=lab)
            tabs.append(finish_table(r[:, ci['initial_mass']], r[:, ci['star_mass']],
                                     logl, logte, lab, [r[:, ci[b]] for b in bands],
                                     round(mh, 3), round(a, 4)))
        print(name, 'afe', afe, len(tabs))
    return vstack(tabs)


def main(argv=None):
    """
    Command-line entry point.

    Parameters
    ----------
    argv : list of str, optional
       Arguments (default: sys.argv[1:]).
    """
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('kind', choices=['basti', 'mist'])
    p.add_argument('src')
    p.add_argument('out')
    p.add_argument('--logage0', type=float, default=9.0)
    p.add_argument('--logage1', type=float, default=10.2)
    p.add_argument('--dlogage', type=float, default=0.04)
    args = p.parse_args(argv)
    t = read_basti(args.src, args) if args.kind == 'basti' else read_mist(args.src, args)
    # keep only metallicities present at every age (a full rectangle)
    ages = np.unique(t['LOGAGE'])
    good = [m for m in np.unique(t['MH']) if len(np.unique(t['LOGAGE'][t['MH'] == m])) == len(ages)]
    t = t[np.isin(t['MH'], good)]
    print('ages', ages, 'metals', np.unique(t['MH']), 'rows', len(t))
    tmp = args.out+'.tmp.fits'
    t.write(tmp, overwrite=True)
    if args.out.endswith('.gz'):
        import gzip, shutil
        with open(tmp, 'rb') as fi, gzip.open(args.out+'.tmp', 'wb') as fo:
            shutil.copyfileobj(fi, fo)
        os.remove(tmp)
        os.rename(args.out+'.tmp', args.out)
    else:
        os.rename(tmp, args.out)


if __name__ == '__main__':
    main()
