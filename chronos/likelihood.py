#!/usr/bin/env python

"""LIKELIHOOD.PY - Multi-band isochrone likelihood in magnitude space

The cluster model is a densely sampled isochrone in N-band magnitude space.
Each sample point carries the number of stars it represents (from the
isochrone's integrated IMF, INT_IMF), so the luminosity function is part of
the model.  Each star is compared with the model using its own per-band
uncertainties (plus a systematic floor), and a broad background term absorbs
field stars and other outliers.  Distance and extinction only shift the model
in magnitude space.

    L_i = f_c * sum_k p_k N(m_i | m_k + mu + R*A_V, Sigma_i) + (1-f_c) * B

p_k are the IMF weights times the selection function (faint magnitude limit),
normalized to one.  B is a uniform density over the data's range in
(first magnitude, colors) space.
"""

import numpy as np
from scipy.spatial import cKDTree

__all__ = ['photprep','dense_isochrone','binary_sheet','extcoef','background_density','MagLikelihood']
from scipy.special import logsumexp, ndtr

# Label transitions that are continuous along the isochrone (PARSEC labels):
# MS->SGB->RGB (MS->RGB for grids without an SGB label, e.g. MIST), and CHeB->blue loop->red loop->EAGB.  Anything else (e.g., the
# RGB tip to the HB) starts a new segment.
_CONTINUOUS = {(0,1),(1,2),(2,3),(1,3),(4,5),(5,6),(6,7),(4,7),(5,7),(7,8)}


def photprep(cat,names,errnames=None,sigsys=0.01,minerr=0.005):
    """
    Put the observed photometry and per-band uncertainties in 2D arrays.

    Parameters
    ----------
    cat : table
       Catalog.
    names : list
       Photometry column names.
    errnames : list, optional
       Uncertainty column names, one per band.  If None, all uncertainties are
       set to sigsys.
    sigsys : float, optional
       Systematic floor added in quadrature to each band.  Default 0.01 mag.
    minerr : float, optional
       Minimum total uncertainty.  Default 0.005 mag.

    Returns
    -------
    phot : numpy.ndarray, shape (N, B)
       Observed magnitudes of the N kept stars in the B bands.
    err : numpy.ndarray, shape (N, B)
       Total uncertainties (mag): the catalog values and sigsys added in
       quadrature, at least minerr.
    good : numpy.ndarray of bool, shape (len(cat),)
       Rows that were kept (finite photometry and uncertainties).

    Raises
    ------
    ValueError
       If errnames does not have one entry per band.
    """
    phot = np.vstack([np.asarray(cat[n],float) for n in names]).T
    if errnames is not None:
        if len(errnames) != len(names):
            raise ValueError('errnames must have one entry per band')
        err = np.vstack([np.asarray(cat[n],float) for n in errnames]).T
    else:
        err = np.zeros_like(phot)
    err = np.sqrt(err**2+sigsys**2)
    err = np.maximum(err,minerr)
    good = np.all(np.isfinite(phot),axis=1) & np.all(np.isfinite(err),axis=1) & np.all(err>0,axis=1)
    return phot[good],err[good],good


def dense_isochrone(iso,names,dmag=0.02,return_mini=False):
    """
    Resample an isochrone densely along its length in magnitude space.

    Parameters
    ----------
    iso : Isochrone object or table
       Isochrone with LABEL, INT_IMF and the photometric columns.
    names : list
       Photometric columns to use.
    dmag : float, optional
       Maximum step between samples, in magnitudes (Euclidean over bands).
       Default 0.02.
    return_mini : bool, optional
       Also return the initial mass of each sample.  Default False.

    Returns
    -------
    phot : numpy.ndarray, shape (K, B)
       Absolute magnitudes of the samples.
    weight : numpy.ndarray, shape (K,)
       Number of stars represented by each sample, per unit initial cluster
       mass (the change in INT_IMF across the sample's slice).
    label : numpy.ndarray of int, shape (K,)
       Evolutionary label of each sample (nearest original point).
    mini : numpy.ndarray, shape (K,)
       Initial mass of each sample in solar masses (only if return_mini=True).

    Raises
    ------
    ValueError
       If no segment of the isochrone has two or more distinct points.

    Notes
    -----
    The isochrone is split into continuous segments (see ``_CONTINUOUS``);
    each segment is sampled at the midpoints of equal path-length slices,
    so every sample owns the stars in its slice.
    """
    data = iso.data if hasattr(iso,'data') else iso
    mag = np.vstack([np.asarray(data[n],float) for n in names]).T
    label = np.asarray(data['LABEL']).astype(int)
    intimf = np.asarray(data['INT_IMF'],float)
    minis = np.asarray(data['MINI'],float)
    order = np.argsort(minis,kind='stable')
    mag,label,intimf,minis = mag[order],label[order],intimf[order],minis[order]
    good = np.all(np.isfinite(mag),axis=1) & np.isfinite(intimf)
    mag,label,intimf,minis = mag[good],label[good],intimf[good],minis[good]

    # Split into continuous segments
    brk = [0]
    for i in range(1,len(label)):
        if label[i]!=label[i-1] and (label[i-1],label[i]) not in _CONTINUOUS:
            brk.append(i)
    brk.append(len(label))

    outphot,outwt,outlab,outmini = [],[],[],[]
    for b0,b1 in zip(brk[:-1],brk[1:]):
        m = mag[b0:b1]
        imf = np.maximum.accumulate(intimf[b0:b1])   # must be non-decreasing
        lab = label[b0:b1]
        mn = minis[b0:b1]
        if len(m)==1:
            # single point (e.g., one HB point): no width, no stars
            continue
        ds = np.sqrt(np.sum(np.diff(m,axis=0)**2,axis=1))
        s = np.concatenate(([0.0],np.cumsum(ds)))
        keep = np.concatenate(([True],ds>0))
        s,m,imf,lab,mn = s[keep],m[keep],imf[keep],lab[keep],mn[keep]
        if len(s)<2:
            continue
        nstep = int(np.ceil(s[-1]/dmag))+1
        # sample at segment midpoints so each sample owns an equal slice
        edges = np.linspace(0,s[-1],nstep+1)
        mid = 0.5*(edges[1:]+edges[:-1])
        ph = np.vstack([np.interp(mid,s,m[:,j]) for j in range(m.shape[1])]).T
        wt = np.diff(np.interp(edges,s,imf))
        # nearest original label
        li = np.clip(np.searchsorted(s,mid),0,len(s)-1)
        outphot.append(ph)
        outwt.append(np.maximum(wt,0.0))
        outlab.append(lab[li])
        outmini.append(np.interp(mid,s,mn))
    if len(outphot)==0:
        raise ValueError('No usable isochrone segments')
    if return_mini:
        return np.vstack(outphot),np.concatenate(outwt),np.concatenate(outlab),np.concatenate(outmini)
    return np.vstack(outphot),np.concatenate(outwt),np.concatenate(outlab)


def binary_sheet(iso,names,dphot,dwt,dlab,dmini,nq=12,qmin=0.1,maxlabel=3):
    """
    Unresolved-binary model from a dense isochrone.

    Each dense sample with LABEL<=maxlabel (MS, SGB, RGB) is a primary of
    mass m1.  Secondaries have m2 = q*m1 with q uniform on [qmin,1]
    (nq bins); their magnitudes come from the main sequence (LABEL 1) of
    the same isochrone.  Secondaries below the lowest MS mass add no light.
    For q near 1 on the RGB the secondary is placed at the end of the MS
    (a small approximation; such systems are rare).

    Parameters
    ----------
    iso : Isochrone object, table or dict
       The isochrone the dense samples were made from (needs LABEL, MINI and
       the photometric columns).
    names : list of str
       Photometric columns, in the order of the columns of dphot.
    dphot : numpy.ndarray, shape (K, B)
       Absolute magnitudes of the dense samples (from dense_isochrone).
    dwt : numpy.ndarray, shape (K,)
       IMF weights of the dense samples.
    dlab : numpy.ndarray of int, shape (K,)
       Labels of the dense samples.
    dmini : numpy.ndarray, shape (K,)
       Initial masses of the dense samples (solar masses).
    nq : int, optional
       Number of mass-ratio bins.  Default 12.
    qmin : float, optional
       Smallest mass ratio.  Default 0.1.
    maxlabel : int, optional
       Last phase used for primaries.  Default 3 (through the RGB).

    Returns
    -------
    bphot : numpy.ndarray, shape (Kb, B)
       Combined absolute magnitudes of primary plus secondary.
    bwt : numpy.ndarray, shape (Kb,)
       Weights: primary weight times dq / (1-qmin), so the binary sheet has
       the same total weight as the primaries.
    """
    data = iso.data if hasattr(iso,'data') else iso
    lab = np.asarray(data['LABEL']).astype(int)
    ms = lab==1
    mms = np.asarray(data['MINI'],float)[ms]
    o = np.argsort(mms)
    mms = mms[o]
    magms = np.vstack([np.asarray(data[n],float)[ms][o] for n in names]).T
    sel = dlab<=maxlabel
    p,w,m1 = dphot[sel],dwt[sel],dmini[sel]
    edges = np.linspace(qmin,1,nq+1)
    qs = 0.5*(edges[1:]+edges[:-1])
    dq = (edges[1]-edges[0])/(1-qmin)
    fp = 10**(-0.4*p)
    out,outw = [],[]
    for q in qs:
        m2 = q*m1
        f2 = np.zeros_like(fp)
        ok = m2>=mms[0]
        if np.any(ok):
            mag2 = np.vstack([np.interp(m2[ok],mms,magms[:,j]) for j in range(len(names))]).T
            f2[ok] = 10**(-0.4*mag2)
        out.append(-2.5*np.log10(fp+f2))
        outw.append(w*dq)
    return np.vstack(out),np.concatenate(outw)


def extcoef(extdict,names):
    """
    Extinction coefficients A_band/A_V for a list of bands.

    Parameters
    ----------
    extdict : dict or tuple
       Coefficients keyed by isochrone column name, or the (dict, table)
       tuple returned by extinction.load().
    names : list of str
       Isochrone photometric columns.

    Returns
    -------
    R : numpy.ndarray, shape (B,)
       A_band/A_V for each band, in the order of names.

    Raises
    ------
    KeyError
       If a band has no coefficient.
    """
    if isinstance(extdict,tuple):   # extinction.load() returns (dict,table)
        extdict = extdict[0]
    return np.array([extdict[n] for n in names],float)


def background_density(phot,pad=0.05):
    """
    Log of a uniform density over the data's range in (first band, colors)
    space, used for field stars.

    The transformation from magnitudes to (m1, m1-m2, ...) has unit
    Jacobian, so this is also a density in magnitude space.

    Parameters
    ----------
    phot : numpy.ndarray, shape (N, B)
       Observed magnitudes.
    pad : float, optional
       Fractional padding added to each side of the 0.5-99.5 percentile
       range.  Default 0.05.

    Returns
    -------
    lnb : float
       Log density (per mag^B).  Each dimension's range is at least 0.1 mag.
    """
    x = np.column_stack([phot[:,0]]+[phot[:,0]-phot[:,j] for j in range(1,phot.shape[1])])
    lo = np.percentile(x,0.5,axis=0)
    hi = np.percentile(x,99.5,axis=0)
    rng = (hi-lo)*(1+2*pad)
    rng = np.maximum(rng,0.1)
    return -np.sum(np.log(rng))


class MagLikelihood:
    """
    Multi-band isochrone likelihood in magnitude space.

    Parameters
    ----------
    phot, err : arrays (N,B)
       Observed photometry and total per-band uncertainties.
    grid : IsoGrid
       Isochrone grid.
    names : list
       Isochrone photometric columns matching the columns of phot.
    extdict : dict, optional
       Extinction coefficients A_band/A_V.  Default is the grid's.
    maglim : array (B,), optional
       Faint limit in each band.  Default is the faintest observed value.
       Use np.inf for bands without a limit.
    brightlim : array (B,), optional
       Bright limit in each band (e.g., saturation or a catalog cut).
       Default None (no bright limit).  Use -np.inf for bands without one.
    limwidth : float, optional
       Width (mag) of the soft selection edge.  Default 0.05.
    dmag : float, optional
       Isochrone sampling step in magnitudes.  Default 0.02.
    knn : int, optional
       Number of nearest model samples summed per star.  Default 64.
    minlabel, maxlabel : int, optional
       Evolutionary phases to include.  Default 1-7 (MS through EAGB).
    binaries : bool, optional
       Include an unresolved-binary sequence (flat mass-ratio distribution,
       q=0.1-1) with its fraction fitted alongside the cluster fraction.
       Default False.
    nq : int, optional
       Number of mass-ratio bins for the binary model.  Default 12.
    diffred : bool, optional
       Differential reddening: pars gets a fifth element, the Gaussian spread
       sigma(A_V).  It adds sigma^2 R R^T to each star's covariance (a
       rank-one term along the reddening vector, handled in closed form).
       Default False.
    grid2 : IsoGrid, optional
       Grid for a second stellar population (e.g., helium-enhanced
       isochrones) with the same age, metallicity, A_V and distance as the
       first.  Its intrinsic number fraction f2 is fitted alongside the
       cluster fraction, the same way as the binary fraction.  It cannot be
       combined with binaries=True.  Default None (one population).
    metal2_offset : float, optional
       [M/H] of the second population minus that of the first (dex), so the
       two can share [Fe/H] when grid2's [M/H] scale differs (e.g., BaSTI
       Y = 0.30 isochrones are about +0.03 dex in [M/H] at the same [Fe/H]
       as Y = 0.247 ones).  Default 0.

    Raises
    ------
    ValueError
       If phot and err differ in shape, there are fewer than two stars, or
       grid2 is given together with binaries=True.

    Attributes
    ----------
    nstars, nbands : int
       Number of stars and bands.
    R : numpy.ndarray, shape (B,)
       Extinction coefficients A_band/A_V.
    lnbg : float
       Log field density (see background_density).
    fbinary : float
       Binary fraction from the last lnlike call (binaries=True only).
    f2 : float
       Second-population fraction from the last lnlike call (grid2 only).

    Examples
    --------
    >>> like = MagLikelihood(phot, err, grid, names, maglim=[20.5, np.inf])
    >>> lnl, fc = like.lnlike([10.05, -1.2, 0.3, 14.0], return_fc=True)
    >>> pmem = like.membership([10.05, -1.2, 0.3, 14.0])
    """

    def __init__(self,phot,err,grid,names,extdict=None,maglim=None,brightlim=None,limwidth=0.05,
                 dmag=0.02,knn=64,minlabel=1,maxlabel=7,binaries=False,nq=12,diffred=False,
                 grid2=None,metal2_offset=0.0):
        self.phot = np.atleast_2d(np.asarray(phot,float))
        self.err = np.atleast_2d(np.asarray(err,float))
        if self.phot.shape!=self.err.shape:
            raise ValueError('phot and err must have the same shape')
        self.nstars,self.nbands = self.phot.shape
        if self.nstars<2:
            raise ValueError('At least two stars are needed (got %d)' % self.nstars)
        if grid2 is not None and binaries:
            raise ValueError('grid2 (two populations) cannot be combined with binaries=True')
        self.grid = grid
        self.grid2 = grid2
        self.metal2_offset = float(metal2_offset)
        self.f2 = 0.0
        self.names = list(names)
        if extdict is None:
            extdict = grid._extdict
        self.R = extcoef(extdict,self.names)
        if maglim is None:
            maglim = np.max(self.phot,axis=0)
        self.maglim = np.broadcast_to(np.asarray(maglim,float),(self.nbands,)).copy()
        if brightlim is None:
            brightlim = -np.inf
        self.brightlim = np.broadcast_to(np.asarray(brightlim,float),(self.nbands,)).copy()
        self.limwidth = limwidth
        self.dmag = dmag
        self.knn = knn
        self.minlabel = minlabel
        self.maxlabel = maxlabel
        self.binaries = binaries
        self.nq = nq
        self.fbinary = 0.0
        self.diffred = diffred
        self._dav = 0.0
        self.lnbg = background_density(self.phot)
        # Constant part of the Gaussian normalization
        self._lnnorm = -0.5*np.sum(np.log(2*np.pi*self.err**2),axis=1)
        self._ivar = 1/self.err**2
        self._cache = {}

    # -- model ---------------------------------------------------------------
    def absolute_model(self,logage,metal,pop=1):
        """
        Dense absolute-magnitude isochrone for one age and metallicity.

        Results are cached by (logage, metal, pop), so repeated calls during
        a fit (which only changes A_V and distance) are free.

        Parameters
        ----------
        logage : float
           log10 of the age in years.
        metal : float
           Metallicity [M/H] (dex).
        pop : int, optional
           1 for the main grid (default), 2 for grid2.

        Returns
        -------
        dphot : numpy.ndarray, shape (K, B)
           Absolute magnitudes of the dense samples.
        dwt : numpy.ndarray, shape (K,)
           IMF weights of the samples.
        dlab : numpy.ndarray of int, shape (K,)
           Labels of the samples.
        bphot, bwt : numpy.ndarray
           Binary-sheet magnitudes and weights (only if binaries=True).
        """
        key = (round(float(logage),6),round(float(metal),6),pop)
        if key in self._cache:
            return self._cache[key]
        g = self.grid2 if pop==2 else self.grid
        if self.minlabel>=g.fast.minlabel and self.maxlabel<=g.fast.maxlabel:
            # fast path: plain arrays, no Table/Isochrone objects
            cols,lab = g.fast(logage,metal,names=self.names,
                              minlabel=self.minlabel,maxlabel=self.maxlabel)
            cols['LABEL'] = lab
            iso = cols
        else:
            iso = g(10**logage,metal,names=self.names,fast=False,
                    minlabel=self.minlabel,maxlabel=self.maxlabel)
        dphot,dwt,dlab,dmini = dense_isochrone(iso,self.names,dmag=self.dmag,return_mini=True)
        out = (dphot,dwt,dlab)
        if self.binaries:
            bphot,bwt = binary_sheet(iso,self.names,dphot,dwt,dlab,dmini,nq=self.nq)
            out = out+(bphot,bwt)
        if len(self._cache)>2000:
            self._cache.clear()
        self._cache[key] = out
        return out

    def model(self,pars):
        """
        Single-star model samples in the observed frame.

        Parameters
        ----------
        pars : array-like
           [logage, metal, A_V, distmod, ...]; extra elements are ignored.

        Returns
        -------
        mphot : numpy.ndarray, shape (K, B)
           Apparent magnitudes of the samples.
        w : numpy.ndarray, shape (K,)
           IMF weights times the selection function (not normalized).
        lab : numpy.ndarray of int, shape (K,)
           Labels of the samples.
        """
        logage,metal,av,mu = pars[:4]
        absphot,wt,lab = self.absolute_model(logage,metal)[:3]
        mphot = absphot + mu + av*self.R
        # soft faint/bright-limit selection in each band
        w = wt*self.selection(mphot)
        return mphot,w,lab

    def model_binary(self,pars):
        """
        Unresolved-binary model samples in the observed frame
        (binaries=True only).

        Parameters
        ----------
        pars : array-like
           [logage, metal, A_V, distmod, ...].

        Returns
        -------
        mphot : numpy.ndarray, shape (Kb, B)
           Apparent magnitudes of the binary samples.
        w : numpy.ndarray, shape (Kb,)
           Weights times the selection function.
        wtot : float
           Total weight before selection (the intrinsic population).
        """
        logage,metal,av,mu = pars[:4]
        bphot,bwt = self.absolute_model(logage,metal)[3:5]
        mphot = bphot + mu + av*self.R
        return mphot,bwt*self.selection(mphot),np.sum(bwt)

    def _component(self,mphot,w,wtot=None):
        """
        Log density of one model component (singles or binaries) at each star.

        Parameters
        ----------
        mphot : numpy.ndarray, shape (K, B)
           Apparent magnitudes of the component's samples.
        w : numpy.ndarray, shape (K,)
           Selected weights of the samples.
        wtot : float, optional
           The component's total weight before selection.  If given, the
           density is per unit of intrinsic population (it integrates to the
           observable fraction); otherwise it is normalized to one.

        Returns
        -------
        lnp : numpy.ndarray, shape (N,)
           Log density at each star, summed over its knn nearest samples.
           -inf if the component has no observable weight.

        Notes
        -----
        With differential reddening (self._dav > 0) each star's covariance is
        D + s^2 R R^T; its inverse and determinant come from the
        Sherman-Morrison formula, so the cost is the same as without it.
        """
        wsum = np.sum(w)
        if not np.isfinite(wsum) or wsum<=0:
            return np.full(self.nstars,-np.inf)
        keep = w>wsum*1e-12
        mphot,w = mphot[keep],w[keep]
        lnp = np.log(w/(np.sum(w) if wtot is None else wtot))
        k = min(self.knn,len(mphot))
        s2 = self._dav**2
        if s2>0:
            # neighbor search in a space compressed along the reddening
            # vector, so points displaced along it by the spread are found
            rhat = self.R/np.linalg.norm(self.R)
            sig = np.median(self.err)
            f = sig/np.sqrt(sig**2+s2*np.sum(self.R**2))
            def squash(x):
                """Shrink the component of x along the reddening vector by f."""
                return x-(1-f)*np.outer(x@rhat,rhat)
            dist,ind = cKDTree(squash(mphot)).query(squash(self.phot),k=k)
        else:
            dist,ind = cKDTree(mphot).query(self.phot,k=k)
        if k==1:
            ind = ind[:,None]
        diff = self.phot[:,None,:]-mphot[ind]          # (N,k,B)
        chi2 = np.sum(diff**2*self._ivar[:,None,:],axis=2)
        lnnorm = self._lnnorm
        if s2>0:
            # Sherman-Morrison for Sigma = D + s2 R R^T
            a = np.sum(diff*(self._ivar*self.R)[:,None,:],axis=2)       # (N,k)
            c = np.sum(self.R**2*self._ivar,axis=1)                       # (N,)
            chi2 = chi2-s2*a**2/(1+s2*c)[:,None]
            lnnorm = lnnorm-0.5*np.log1p(s2*c)
        return logsumexp(-0.5*chi2+lnp[ind],axis=1)+lnnorm

    def selection(self,mphot):
        """
        Soft selection function at model points.

        Each limit is a normal CDF of width limwidth, so the edge is smooth
        and the likelihood stays continuous in A_V and distance.

        Parameters
        ----------
        mphot : numpy.ndarray, shape (K, B)
           Apparent magnitudes.

        Returns
        -------
        sel : numpy.ndarray, shape (K,)
           Probability (0-1) that a star at each point is in the catalog.
        """
        sel = np.ones(len(mphot))
        for j in range(self.nbands):
            if np.isfinite(self.maglim[j]):
                sel *= ndtr((self.maglim[j]-mphot[:,j])/self.limwidth)
            if np.isfinite(self.brightlim[j]):
                sel *= ndtr((mphot[:,j]-self.brightlim[j])/self.limwidth)
        return sel

    def inrange(self,pars):
        """
        Check whether parameters are inside the allowed range.

        Parameters
        ----------
        pars : array-like
           [logage, metal, A_V, distmod] plus, optionally, sigma(A_V) (with
           diffred=True, 0-3 mag) or a fixed cluster fraction (0-1).

        Returns
        -------
        ok : bool
           True if age and metallicity are inside the grid (and grid2, if
           given), A_V >= 0 and the optional fifth element is in its range.
        """
        logage,metal,av,mu = pars[:4]
        g = self.grid
        if not (np.log10(g.minage)<=logage<=np.log10(g.maxage)):
            return False
        if not (g.minmetal<=metal<=g.maxmetal):
            return False
        if av<0:
            return False
        g2 = self.grid2
        if g2 is not None:
            # the second population must also be inside its own grid
            if not (np.log10(g2.minage)<=logage<=np.log10(g2.maxage)):
                return False
            if not (g2.minmetal<=metal+self.metal2_offset<=g2.maxmetal):
                return False
        if len(pars)>4:
            if self.diffred:
                if not (0<=pars[4]<=3):
                    return False
            elif not (0<pars[4]<=1):
                return False
        return True

    # -- likelihood ------------------------------------------------------------
    def lnlike_stars(self,pars):
        """
        Log cluster density at each star.

        Parameters
        ----------
        pars : array-like
           [logage, metal, A_V, distmod] or, with diffred=True,
           [..., sigma(A_V)].

        Returns
        -------
        lncl : numpy.ndarray, shape (N,)
           Log of the cluster density at each star, normalized over the
           observable part of the isochrone.  With binaries, it uses the
           current self.fbinary; with grid2, the current self.f2.
        """
        self._dav = float(pars[4]) if (self.diffred and len(pars)>4) else 0.0
        mphot,w,lab = self.model(pars)
        if self.grid2 is not None:
            # Two populations, each per unit of its intrinsic population (as
            # for binaries), so that f2 is the intrinsic fraction of the
            # second one.  The mixing code is shared with the binary model.
            absphot,wt = self.absolute_model(pars[0],pars[1])[:2]
            lns = self._component(mphot,w,np.sum(wt))
            abs2,wt2 = self.absolute_model(pars[0],pars[1]+self.metal2_offset,pop=2)[:2]
            m2 = abs2 + pars[3] + pars[2]*self.R
            w2 = wt2*self.selection(m2)
            lnb = self._component(m2,w2,np.sum(wt2))
            self._lns,self._lnb = lns,lnb
            self._As,self._Ab = np.sum(w)/np.sum(wt),np.sum(w2)/np.sum(wt2)
            return self._mix(self.f2)
        if not self.binaries:
            return self._component(mphot,w)
        # Binaries: components per unit intrinsic population, so that fbinary
        # is the intrinsic binary fraction (binaries are brighter and pass the
        # faint limit more often).  A_s, A_b are the observable fractions.
        absphot,wt = self.absolute_model(pars[0],pars[1])[:2]
        lns = self._component(mphot,w,np.sum(wt))
        bph,bw,bwtot = self.model_binary(pars)
        lnb = self._component(bph,bw,bwtot)
        self._lns,self._lnb = lns,lnb
        self._As,self._Ab = np.sum(w)/np.sum(wt),np.sum(bw)/bwtot
        return self._mix(self.fbinary)

    def _mix(self,fb):
        """
        Log cluster density for a given intrinsic binary fraction (or, with
        grid2, second-population fraction).

        Parameters
        ----------
        fb : float
           Intrinsic binary fraction (clipped to 1e-6 - 1-1e-6).

        Returns
        -------
        lncl : numpy.ndarray, shape (N,)
           log{[(1-fb) p_s + fb p_b] / [(1-fb) A_s + fb A_b]}, where A_s and
           A_b are the observable fractions from the last lnlike_stars call.
        """
        fb = np.clip(fb,1e-6,1-1e-6)
        norm = (1-fb)*self._As+fb*self._Ab
        return np.logaddexp(np.log(1-fb)+self._lns,np.log(fb)+self._lnb)-np.log(norm)

    def lnlike(self,pars,fc=None,return_fc=False):
        """
        Total log likelihood.

        Parameters
        ----------
        pars : array-like
           [logage, metal, A_V, distmod].  The fifth element, if present, is
           sigma(A_V) with diffred=True, or else a fixed cluster fraction.
        fc : float, optional
           Fixed cluster fraction.  If not given (here or in pars), it is set
           to its maximum-likelihood value by EM.
        return_fc : bool, optional
           Also return the cluster fraction.  Default False.

        Returns
        -------
        lnl : float
           Log likelihood; -inf if pars are out of range.
        fc : float
           Cluster fraction used (only if return_fc=True; NaN if out of range).
        """
        pars = np.asarray(pars,float)
        if not self.inrange(pars):
            return (-np.inf,np.nan) if return_fc else -np.inf
        if fc is None and len(pars)>4 and not self.diffred:
            fc = pars[4]
        lncl = self.lnlike_stars(pars)
        if self.binaries or self.grid2 is not None:
            fcp,fb = self.profile_fc_fb()
            if self.binaries:
                self.fbinary = fb
            else:
                self.f2 = fb
            lncl = self._mix(fb)
            if fc is None:
                fc = fcp
        if fc is None:
            fc = self.profile_fc(lncl)
        fc = np.clip(fc,1e-6,1-1e-9)
        ll = np.sum(np.logaddexp(np.log(fc)+lncl,np.log(1-fc)+self.lnbg))
        if not np.isfinite(ll):
            ll = -np.inf
        return (ll,fc) if return_fc else ll

    def profile_fc(self,lncl,niter=50):
        """
        Maximum-likelihood cluster fraction by expectation maximization.

        Parameters
        ----------
        lncl : numpy.ndarray, shape (N,)
           Log cluster density at each star.
        niter : int, optional
           Maximum number of iterations.  Default 50 (stops at a change
           below 1e-6).

        Returns
        -------
        fc : float
           Cluster fraction.
        """
        fc = 0.9
        for i in range(niter):
            a = np.log(fc)+lncl
            b = np.log(1-fc)+self.lnbg
            r = np.exp(a-np.logaddexp(a,b))
            fnew = np.clip(np.mean(r),1e-6,1-1e-9)
            if abs(fnew-fc)<1e-6:
                fc = fnew
                break
            fc = fnew
        return fc

    def profile_fc_fb(self):
        """
        Maximum-likelihood cluster and intrinsic binary fractions (or, with
        grid2, the second-population fraction in place of the binary one).

        A bounded one-dimensional search in fb, with the cluster fraction set
        by EM at each trial.  Uses the components stored by the last
        lnlike_stars call.

        Returns
        -------
        fc : float
           Cluster fraction.
        fb : float
           Intrinsic binary fraction.
        """
        import scipy.optimize
        def negll(fb):
            """Negative log likelihood at binary fraction fb (fc profiled)."""
            lncl = self._mix(fb)
            fc = self.profile_fc(lncl)
            return -np.sum(np.logaddexp(np.log(fc)+lncl,np.log(1-fc)+self.lnbg))
        r = scipy.optimize.minimize_scalar(negll,bounds=(1e-4,0.9999),method='bounded',
                                           options={'xatol':1e-3})
        fb = r.x
        return self.profile_fc(self._mix(fb)),fb

    def membership(self,pars,fc=None):
        """
        Probability that each star belongs to the cluster.

        Parameters
        ----------
        pars : array-like
           [logage, metal, A_V, distmod] (or with sigma(A_V), see lnlike).
        fc : float, optional
           Cluster fraction.  Default: its maximum-likelihood value.

        Returns
        -------
        pmem : numpy.ndarray, shape (N,)
           f_c p_cl / [f_c p_cl + (1-f_c) p_field] for each star.
        """
        if self.binaries or self.grid2 is not None:
            ll,fcp = self.lnlike(pars,return_fc=True)   # sets fbinary or f2
            fc = fcp if fc is None else fc
        lncl = self.lnlike_stars(pars)
        if fc is None:
            fc = pars[4] if (len(pars)>4 and not self.diffred) else self.profile_fc(lncl)
        a = np.log(fc)+lncl
        b = np.log(1-fc)+self.lnbg
        return np.exp(a-np.logaddexp(a,b))

    # -- coarse scans for the starting points --------------------------------
    def coarse_scan_like(self,logages,metals,avs,mus,nsub=1000,inflate=0.05,seed=0,verbose=False):
        """
        Coarse grid of the likelihood itself, for starting points.

        Uses a random subsample of nsub stars with uncertainties inflated by
        `inflate` mag (in quadrature), so the peaks are wide enough for a
        coarse grid.  It complements coarse_scan, which can prefer the wrong
        basin when field contamination is high.

        Parameters
        ----------
        logages, metals, avs, mus : array-like
           Grid values of log age, [M/H], A_V and distance modulus.
        nsub : int, optional
           Number of stars used.  Default 1000.
        inflate : float, optional
           Uncertainty added in quadrature (mag).  Default 0.05.
        seed : int, optional
           Random seed for the subsample.  Default 0.
        verbose : bool, optional
           Print progress.  Default False.

        Returns
        -------
        best : list
           [logage, metal, A_V, distmod] of the best cell.
        score : numpy.ndarray, shape (len(logages), len(metals), len(avs), len(mus))
           -lnL in each cell (inf where out of range).
        """
        rng = np.random.default_rng(seed)
        idx = np.arange(self.nstars)
        if self.nstars>nsub:
            idx = np.sort(rng.choice(self.nstars,nsub,replace=False))
        sub = MagLikelihood(self.phot[idx],np.sqrt(self.err[idx]**2+inflate**2),self.grid,self.names,
                            extdict=dict(zip(self.names,self.R)),maglim=self.maglim,
                            brightlim=self.brightlim,limwidth=self.limwidth,
                            dmag=max(self.dmag,0.03),knn=32,minlabel=self.minlabel,
                            maxlabel=self.maxlabel)
        score = np.full((len(logages),len(metals),len(avs),len(mus)),np.inf)
        for i,la in enumerate(logages):
            for j,mt in enumerate(metals):
                if not sub.inrange([la,mt,0.0,0.0]):
                    continue
                for k,av in enumerate(avs):
                    for l,mu in enumerate(mus):
                        ll = sub.lnlike([la,mt,av,mu])
                        if np.isfinite(ll):
                            score[i,j,k,l] = -ll
                if verbose:
                    print('coarse-like logage=%.3f metal=%.2f best=%.1f' % (la,mt,np.min(score[i,j])))
        ib = np.unravel_index(np.argmin(score),score.shape)
        best = [logages[ib[0]],metals[ib[1]],avs[ib[2]],mus[ib[3]]]
        return best,score

    def coarse_scan(self,logages,metals,avs,mus,cap=3.0,verbose=False):
        """
        Fast symmetric nearest-neighbor score for the starting grid search.

        The score is the mean squared distance from each star to the nearest
        model sample (in units of its uncertainty, capped at `cap` sigma), plus
        the IMF-weighted mean squared distance from each observable model
        sample to the nearest star.  The second term penalizes isochrone
        sections where no stars are seen.

        Parameters
        ----------
        logages, metals, avs, mus : array-like
           Grid values of log age, [M/H], A_V and distance modulus.
        cap : float, optional
           Cap on each distance, in sigma.  Default 3.
        verbose : bool, optional
           Print progress.  Default False.

        Returns
        -------
        best : list
           [logage, metal, A_V, distmod] of the best cell.
        score : numpy.ndarray, shape (len(logages), len(metals), len(avs), len(mus))
           Score in each cell (lower is better; inf where out of range).
        """
        dtree = cKDTree(self.phot)
        sig = np.sqrt(np.mean(self.err**2,axis=1))
        msig = np.median(sig)
        score = np.full((len(logages),len(metals),len(avs),len(mus)),np.inf)
        for i,la in enumerate(logages):
            for j,mt in enumerate(metals):
                if not self.inrange([la,mt,0.0,0.0]):
                    continue
                absphot,wt,lab = self.absolute_model(la,mt)[:3]
                atree = cKDTree(absphot)
                for k,av in enumerate(avs):
                    for l,mu in enumerate(mus):
                        shift = mu+av*self.R
                        d1,_ = atree.query(self.phot-shift,k=1)
                        t1 = np.mean(np.minimum((d1/sig)**2,cap**2))
                        mph = absphot+shift
                        w = wt*self.selection(mph)
                        if np.sum(w)<=0:
                            continue
                        d2,_ = dtree.query(mph,k=1)
                        t2 = np.sum(w*np.minimum((d2/msig)**2,cap**2))/np.sum(w)
                        score[i,j,k,l] = t1+t2
                if verbose:
                    print('coarse logage=%.3f metal=%.2f best=%.3f' % (la,mt,np.min(score[i,j])))
        ib = np.unravel_index(np.argmin(score),score.shape)
        best = [logages[ib[0]],metals[ib[1]],avs[ib[2]],mus[ib[3]]]
        return best,score
