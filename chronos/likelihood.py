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
    phot : array (N,B)
    err : array (N,B)
    good : boolean array (len(cat),)
       Rows that were kept (finite photometry and uncertainties).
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

    Returns
    -------
    phot : array (K,B)
       Absolute magnitudes of the samples.
    weight : array (K,)
       Number of stars represented by each sample (per unit initial mass).
    label : array (K,)
       Evolutionary label of each sample.
    mini : array (K,)
       Initial mass of each sample (only if return_mini=True).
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

    Returns
    -------
    bphot : array (Kb,B)
       Combined absolute magnitudes.
    bwt : array (Kb,)
       Weights (primary weight times dq / (1-qmin)).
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
    """ Extinction coefficients A_band/A_V as an array."""
    if isinstance(extdict,tuple):   # extinction.load() returns (dict,table)
        extdict = extdict[0]
    return np.array([extdict[n] for n in names],float)


def background_density(phot,pad=0.05):
    """
    Uniform density over the data's range in (first band, colors) space.
    The transformation from magnitudes to (m1, m1-m2, ...) has unit Jacobian,
    so this is also a density in magnitude space.

    Returns the log density.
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
    """

    def __init__(self,phot,err,grid,names,extdict=None,maglim=None,brightlim=None,limwidth=0.05,
                 dmag=0.02,knn=64,minlabel=1,maxlabel=7,binaries=False,nq=12,diffred=False):
        self.phot = np.asarray(phot,float)
        self.err = np.asarray(err,float)
        self.nstars,self.nbands = self.phot.shape
        self.grid = grid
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
    def absolute_model(self,logage,metal):
        """ Dense absolute-magnitude isochrone, cached by (logage,metal)."""
        key = (round(float(logage),6),round(float(metal),6))
        if key in self._cache:
            return self._cache[key]
        g = self.grid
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
        """ Observed-frame model samples and normalized weights."""
        logage,metal,av,mu = pars[:4]
        absphot,wt,lab = self.absolute_model(logage,metal)[:3]
        mphot = absphot + mu + av*self.R
        # soft faint-limit selection in each band
        w = wt*self.selection(mphot)
        return mphot,w,lab

    def model_binary(self,pars):
        """ Observed-frame binary samples, selected weights and the total
        intrinsic weight (binaries=True only)."""
        logage,metal,av,mu = pars[:4]
        bphot,bwt = self.absolute_model(logage,metal)[3:5]
        mphot = bphot + mu + av*self.R
        return mphot,bwt*self.selection(mphot),np.sum(bwt)

    def _component(self,mphot,w,wtot=None):
        """
        log density of one model component at each star.  With wtot (the
        component's total weight before selection), the density is per unit
        of intrinsic population, so it integrates to the observable fraction.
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
            # neighbour search in a space compressed along the reddening
            # vector, so points displaced along it by the spread are found
            rhat = self.R/np.linalg.norm(self.R)
            sig = np.median(self.err)
            f = sig/np.sqrt(sig**2+s2*np.sum(self.R**2))
            def squash(x):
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
        """ Soft selection function (faint and bright limits) at model points."""
        sel = np.ones(len(mphot))
        for j in range(self.nbands):
            if np.isfinite(self.maglim[j]):
                sel *= ndtr((self.maglim[j]-mphot[:,j])/self.limwidth)
            if np.isfinite(self.brightlim[j]):
                sel *= ndtr((mphot[:,j]-self.brightlim[j])/self.limwidth)
        return sel

    def inrange(self,pars):
        logage,metal,av,mu = pars[:4]
        g = self.grid
        if not (np.log10(g.minage)<=logage<=np.log10(g.maxage)):
            return False
        if not (g.minmetal<=metal<=g.maxmetal):
            return False
        if av<0:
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
        Per-star log likelihood terms.

        Returns
        -------
        lncl : array (N,)
           log of the cluster density at each star (normalized over the
           observable part of the isochrone).
        """
        self._dav = float(pars[4]) if (self.diffred and len(pars)>4) else 0.0
        mphot,w,lab = self.model(pars)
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
        """ Normalized cluster density for intrinsic binary fraction fb."""
        fb = np.clip(fb,1e-6,1-1e-6)
        norm = (1-fb)*self._As+fb*self._Ab
        return np.logaddexp(np.log(1-fb)+self._lns,np.log(fb)+self._lnb)-np.log(norm)

    def lnlike(self,pars,fc=None,return_fc=False):
        """
        Total log likelihood.

        pars = [logage, metal, A_V, distmod] or [..., fc].  If fc is not given
        in pars or as a keyword, it is set to its maximum-likelihood value
        (profiled with a few EM iterations).
        """
        pars = np.asarray(pars,float)
        if not self.inrange(pars):
            return (-np.inf,np.nan) if return_fc else -np.inf
        if fc is None and len(pars)>4 and not self.diffred:
            fc = pars[4]
        lncl = self.lnlike_stars(pars)
        if self.binaries:
            fcp,fb = self.profile_fc_fb()
            self.fbinary = fb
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
        """ Maximum-likelihood cluster fraction by EM."""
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
        Maximum-likelihood cluster fraction and intrinsic binary fraction:
        a bounded 1D search in fb with the cluster fraction set by EM.
        """
        import scipy.optimize
        def negll(fb):
            lncl = self._mix(fb)
            fc = self.profile_fc(lncl)
            return -np.sum(np.logaddexp(np.log(fc)+lncl,np.log(1-fc)+self.lnbg))
        r = scipy.optimize.minimize_scalar(negll,bounds=(1e-4,0.9999),method='bounded',
                                           options={'xatol':1e-3})
        fb = r.x
        return self.profile_fc(self._mix(fb)),fb

    def membership(self,pars,fc=None):
        """ Probability that each star belongs to the cluster."""
        if self.binaries:
            ll,fcp = self.lnlike(pars,return_fc=True)   # sets fbinary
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
        Coarse grid of the actual likelihood, on a random subsample of nsub
        stars with uncertainties inflated by `inflate` mag (in quadrature) so
        the peaks are wide enough for a coarse grid.  Complements the
        nearest-neighbour scan, which can prefer the wrong basin when the
        field contamination is high.

        Returns best [logage, metal, av, mu] and a score cube (-lnL).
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
        Fast symmetric nearest-neighbour score for the starting grid search.
        For each star, the distance to the nearest model sample (in units of
        its uncertainty, capped at `cap` sigma); plus, for the observable part
        of the model, the weighted distance to the nearest star.  The second
        term penalizes isochrone sections where no stars are seen.

        Returns best [logage, metal, av, mu] and the score cube.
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
