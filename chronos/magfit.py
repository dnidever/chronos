#!/usr/bin/env python

"""MAGFIT.PY - Fit isochrones to multi-band photometry in magnitude space

Uses the likelihood in likelihood.py.  The parameters are
[log10(age/yr), [M/H], A_V, distance modulus] and, optionally, the
differential-reddening spread sigma(A_V).  The cluster fraction (and the
binary fraction, with the binary model) is profiled: set to its best value
at each step.

The main function is fit(); simulate_cluster() makes test catalogs.
"""

import numpy as np
import scipy.optimize
from astropy.table import Table
from . import likelihood as lk

PARNAMES = ['logage','metal','ext','distmod']


def parse_fixed(fixed):
    """
    Turn a dictionary of fixed values into {index: value} in the internal
    parameter vector [logage, metal, ext, distmod, dav].

    Parameters
    ----------
    fixed : dict or None
       Fixed values.  Keys (case-insensitive): age (years), logage,
       metal/feh/fe_h/mh (dex), ext/extinction/av (mag), distance/dist (kpc),
       distmod (mag), dav/sigav/diffred (mag).

    Returns
    -------
    fixvals : dict
       {parameter index: value}; empty if fixed is None.

    Raises
    ------
    ValueError
       If a key is not recognized.

    Examples
    --------
    >>> parse_fixed({'distance': 10.0, 'av': 0.1})
    {3: 15.0, 2: 0.1}
    """
    out = {}
    if fixed is None:
        return out
    for n,v in fixed.items():
        k = n.lower()
        if k=='age':
            out[0] = np.log10(v)
        elif k=='logage':
            out[0] = float(v)
        elif k in ('metal','feh','fe_h','mh'):
            out[1] = float(v)
        elif k in ('ext','extinction','av'):
            out[2] = float(v)
        elif k in ('distance','dist'):
            out[3] = 5*np.log10(v*1e3)-5
        elif k=='distmod':
            out[3] = float(v)
        elif k in ('dav','sigav','diffred'):
            out[4] = float(v)
        else:
            raise ValueError('Unknown fixed parameter '+n)
    return out


def parse_priors(priors):
    """
    Turn a dictionary of Gaussian priors into {index: (mean, sigma)} in the
    internal parameter vector [logage, metal, ext, distmod, dav].

    Parameters
    ----------
    priors : dict or None
       {name: (mean, sigma)} with the same names and units as parse_fixed
       (e.g., ``{'metal': (-1.2, 0.1)}`` or ``{'distance': (8.9, 0.1)}``,
       distance in kpc).  Priors given in years (age) or kpc (distance) are
       converted to log age and distance modulus to first order.

    Returns
    -------
    pri : dict
       {parameter index: (mean, sigma)} in internal units; empty if priors
       is None.

    Raises
    ------
    ValueError
       If a name is not recognized or a sigma is not positive.

    Examples
    --------
    >>> parse_priors({'metal': (-1.2, 0.1)})
    {1: (-1.2, 0.1)}
    """
    out = {}
    if not priors:
        return out
    for n,(m,s) in priors.items():
        if not s>0:
            raise ValueError('Prior sigma must be positive for '+n)
        (i,mi), = parse_fixed({n:m}).items()
        k = n.lower()
        if k=='age':
            s = s/(m*np.log(10))
        elif k in ('distance','dist'):
            s = 5/np.log(10)*s/m
        out[i] = (mi,float(s))
    return out


def lnprior(p,pri):
    """
    Log of the Gaussian priors (up to a constant).

    Parameters
    ----------
    p : array-like
       Full parameter vector [logage, metal, ext, distmod, dav].
    pri : dict
       Output of parse_priors.

    Returns
    -------
    lnp : float
       Sum of -0.5*((p[i]-mean)/sigma)**2 over the priors (0 if none).
    """
    return -0.5*sum(((p[i]-m)/s)**2 for i,(m,s) in pri.items())


def _full(theta,free,fixvals):
    """
    Build the full internal parameter vector from the free parameters.

    Parameters
    ----------
    theta : array-like
       Values of the free parameters, in the order of free.
    free : numpy.ndarray of int
       Indices of the free parameters in [logage, metal, ext, distmod, dav].
    fixvals : dict
       {index: value} for the fixed parameters.

    Returns
    -------
    p : numpy.ndarray, shape (5,)
       [logage, metal, ext, distmod, dav].
    """
    p = np.zeros(5)
    p[free] = theta
    for i,v in fixvals.items():
        p[i] = v
    return p


def numerical_hessian(f,x,steps):
    """
    Central-difference Hessian of a scalar function.

    Parameters
    ----------
    f : callable
       Function of a 1D array returning a float.
    x : array-like, shape (n,)
       Point at which to evaluate the Hessian.
    steps : array-like, shape (n,)
       Finite-difference step in each parameter.

    Returns
    -------
    h : numpy.ndarray, shape (n, n)
       Symmetric matrix of second derivatives.

    Notes
    -----
    Costs 1 + 2n + 2n(n-1) function evaluations.
    """
    x = np.asarray(x,float)
    n = len(x)
    h = np.zeros((n,n))
    f0 = f(x)
    for i in range(n):
        ei = np.zeros(n); ei[i] = steps[i]
        fp,fm = f(x+ei),f(x-ei)
        h[i,i] = (fp-2*f0+fm)/steps[i]**2
        for j in range(i):
            ej = np.zeros(n); ej[j] = steps[j]
            fpp = f(x+ei+ej); fpm = f(x+ei-ej)
            fmp = f(x-ei+ej); fmm = f(x-ei-ej)
            h[i,j] = h[j,i] = (fpp-fpm-fmp+fmm)/(4*steps[i]*steps[j])
    return h


def fit(cat,catnames,grid,isonames,caterrnames=None,sigsys=0.01,maglim=None,brightlim=None,limwidth=0.05,
        initpar=None,fixed=None,logages=None,metals=None,avs=None,mus=None,
        dmag=0.02,knn=64,nstart=6,coarse_like=True,binaries=False,maxlabel=7,diffred=False,mcmc=False,nwalkers=32,nsteps=2000,burn=None,
        grid2=None,metal2_offset=0.0,priors=None,verbose=False):
    """
    Fit an isochrone to multi-band photometry in magnitude space.

    Parameters
    ----------
    cat : table
       Catalog of the cluster region (members and field stars).
    catnames, isonames : list
       Matching photometry columns in the catalog and the isochrone grid.
    grid : IsoGrid
    caterrnames : list, optional
       Per-band uncertainty columns.
    sigsys : float, optional
       Systematic floor added in quadrature to every band (covers calibration
       and isochrone errors).  Default 0.01 mag.
    brightlim : float or list, optional
       Bright limit per band.  Default None.
    limwidth : float, optional
       Width of the soft selection edges.  Default 0.05 mag.
    maglim : float or list, optional
       Faint limit per band.  Default is the faintest value in the data.
    initpar : list, optional
       Starting [logage, metal, ext, distmod].  If None, a coarse scan is run.
    fixed : dict, optional
       Fixed parameters (see parse_fixed).
    logages, metals, avs, mus : arrays, optional
       Coarse-scan grids.  Defaults: grid ages with 8<=logage<=max, all grid
       metallicities, A_V in [0,0.1,0.25,0.5,1,2], distmod 5-22 in 0.5 steps.
    dmag, knn : optional
       Isochrone sampling step and number of neighbors (see MagLikelihood).
    binaries : bool, optional
       Model unresolved binaries (see MagLikelihood).  Default False.
    diffred : bool, optional
       Fit a differential-reddening spread sigma(A_V) (output column 'dav').
       Default False.
    maxlabel : int, optional
       Last evolutionary phase in the model: 7 (default) through the early
       AGB, 3 for the MS, SGB and RGB only (e.g., when the models' horizontal
       branch does not match the cluster's).
    grid2 : IsoGrid, optional
       Grid for a second population with the same age, metallicity, A_V and
       distance (e.g., helium-enhanced isochrones); its fraction is fitted
       and returned as 'f2' (see MagLikelihood).  The coarse scans use the
       first grid only.  Default None.
    metal2_offset : float, optional
       [M/H] of the second population minus the first's (dex).  Default 0.
    priors : dict, optional
       Gaussian priors, {name: (mean, sigma)} with the names of
       ``fixed`` (e.g., ``{'metal': (-1.2, 0.1)}`` for a spectroscopic
       metallicity).  They are added to the log likelihood in the
       optimization, the Hessian and emcee; the output 'lnlike' is the
       likelihood alone and 'lnprior' the prior term.  Default None.
    nstart : int, optional
       Number of coarse-scan starting points refined (split between the two
       scans).  Default 6.
    coarse_like : bool, optional
       Also run the likelihood-based coarse scan.  Default True.
    mcmc : bool, optional
       Run emcee for the uncertainties.  Default False (Hessian errors).

    Returns
    -------
    out : table
       Best values, uncertainties, cluster fraction, log likelihood.
    like : MagLikelihood
       The likelihood object (has the data and model).
    """
    phot,err,good = lk.photprep(cat,catnames,caterrnames,sigsys=sigsys)
    if verbose:
        print('Using %d of %d stars, bands: %s' % (len(phot),len(cat),', '.join(catnames)))
    like = lk.MagLikelihood(phot,err,grid,isonames,maglim=maglim,brightlim=brightlim,
                            limwidth=limwidth,dmag=dmag,knn=knn,binaries=binaries,maxlabel=maxlabel,
                            diffred=diffred,grid2=grid2,
                            metal2_offset=metal2_offset)

    fixvals = parse_fixed(fixed)
    pri = parse_priors(priors)
    if not diffred:
        fixvals[4] = 0.0
    free = np.array([i for i in range(5) if i not in fixvals])
    lp = (lambda p: p) if diffred else (lambda p: p[:4])   # what the likelihood takes

    # Coarse scan
    if initpar is None:
        if logages is None:
            la = np.log10(grid.ages)
            logages = la[la>=8.0]
        if metals is None:
            metals = grid.metals
        if avs is None:
            avs = np.array([0,0.1,0.25,0.5,1.0,2.0])
        if mus is None:
            mus = np.arange(5.0,22.01,0.5)
        grids = [np.atleast_1d(logages),np.atleast_1d(metals),np.atleast_1d(avs),np.atleast_1d(mus)]
        for i,v in fixvals.items():
            if i<4:          # the scans cover the four main parameters
                grids[i] = np.array([v])
        # Two coarse scans (fast nearest-neighbor score, and the likelihood on
        # a subsample with inflated errors); the best (A_V, distmod) of the
        # best (age, metal) cells of each are refined.  One start is not
        # enough: the age-extinction-distance degeneracy and field stars
        # leave separate local maxima.
        start,score = like.coarse_scan(*grids,verbose=verbose)
        starts = _best_cells(score,grids,(nstart+1)//2)
        if coarse_like:
            start2,score2 = like.coarse_scan_like(*grids,verbose=verbose)
            for st in _best_cells(score2,grids,nstart//2+1):
                if not any(np.allclose(st,x) for x in starts):
                    starts.append(st)
        if verbose:
            print('Coarse scan best: logage=%.3f metal=%.2f A_V=%.2f distmod=%.2f' % tuple(start))
    else:
        start = np.zeros(5)
        start[:len(initpar)] = np.asarray(initpar,float)
        if diffred and len(initpar)<5:
            start[4] = 0.1
        for i,v in fixvals.items():
            start[i] = v
        starts = [start]

    # parameter box: with a second population, the age and metallicity
    # range common to both grids
    bgrid = grid if grid2 is None else _CommonRange(grid,grid2,metal2_offset)
    lo_b,hi_b = _bounds(free,bgrid)
    pscale = np.array([0.1,0.15,0.05,0.1,0.05])[free]

    def nll(theta):
        """
        Negative log likelihood of the free parameters.

        Points outside the bounds are evaluated at the nearest point inside,
        plus a smooth quadratic penalty, so the simplex can settle on a grid
        edge instead of meeting a wall of invalid values.  Returns 1e30 if
        the likelihood itself is not finite.
        """
        theta = np.asarray(theta,float)
        tc = np.clip(theta,lo_b,hi_b)
        pfull = _full(tc,free,fixvals)
        ll = like.lnlike(lp(pfull))
        if not np.isfinite(ll):
            return 1e30
        return -ll-lnprior(pfull,pri)+1e3*np.sum(((theta-tc)/pscale)**2)

    def simplex_for(x0,scale):
        """Initial Nelder-Mead simplex around x0 with steps scale.  Steps go
        inward at the grid edges so no vertex is clipped onto another."""
        lo,hi = _bounds(free,bgrid)
        verts = [x0]
        for i in range(len(x0)):
            v = x0.copy()
            v[i] = x0[i]+scale[i] if x0[i]+scale[i]<=hi[i] else x0[i]-scale[i]
            verts.append(v)
        return np.array([_nudge_inside(v,free,bgrid) for v in verts])

    def nelder_mead(x0,scale,xatol,fatol):
        """Run Nelder-Mead on nll from x0 (moved inside the bounds)."""
        x0 = _nudge_inside(np.asarray(x0,float),free,bgrid)
        return scipy.optimize.minimize(nll,x0,method='Nelder-Mead',
                                       options={'initial_simplex':simplex_for(x0,scale),'xatol':xatol,
                                                'fatol':fatol,'maxiter':2000,'maxfev':4000})

    # Refine with Nelder-Mead (likelihood has kinks at grid nodes, so avoid
    # gradient methods): a loose pass from every start, then tighter passes
    # from the two best distinct ones, and a final restart from the best
    # (a fresh simplex catches one that collapsed early).
    scale = pscale.copy()
    starts = [list(st[:4])+[st[4] if len(st)>4 else (0.1 if diffred else 0.0)] for st in starts]
    if len(starts)==0:
        raise ValueError('The coarse scan found no valid starting point')
    trials = [nelder_mead(np.array(st,float)[free],scale,1e-2,0.5) for st in starts]
    if verbose:
        for st,r in zip(starts,trials):
            print('  start',np.round(st,3),'-> lnL=%.2f' % -r.fun)
    order = np.argsort([r.fun for r in trials])
    polish = [trials[order[0]]]
    for k in order[1:]:
        # second candidate: the next best that is not the same solution
        if np.any(np.abs(trials[k].x-polish[0].x)>pscale):
            polish.append(trials[k])
            break
    finals = []
    for r in polish:
        sc = scale.copy()
        for it in range(2):
            sc = sc*0.3
            r = nelder_mead(np.clip(r.x,lo_b,hi_b),sc,1e-3,1e-2)
        finals.append(r)
    res = min(finals,key=lambda r: r.fun)
    r2 = nelder_mead(np.clip(res.x,lo_b,hi_b),scale*0.3,1e-3,1e-2)
    if r2.fun<res.fun:
        res = r2
    res.x = np.clip(res.x,lo_b,hi_b)
    nstartused = len(starts)
    best = _full(res.x,free,fixvals)
    lnlmax,fc = like.lnlike(lp(best),return_fc=True)
    if verbose:
        print('ML: logage=%.3f metal=%.3f A_V=%.3f distmod=%.3f sigAV=%.3f fc=%.3f lnL=%.2f' % (*best,fc,lnlmax))

    # Uncertainties
    perr = np.full(5,np.nan)
    cov = None
    if mcmc:
        samples,lnp = run_mcmc(like,best,free,fixvals,nwalkers=nwalkers,nsteps=nsteps,burn=burn,verbose=verbose,
                               priors=pri)
        med = np.median(samples,axis=0)
        lo,hi = np.percentile(samples,[16,84],axis=0)
        perr[free] = 0.5*(hi-lo)
        cov = np.cov(samples.T)
    else:
        steps = np.array([0.02,0.02,0.01,0.01,0.01])[free]
        try:
            h = numerical_hessian(nll,res.x,steps)
            cov = np.linalg.inv(h)
            d = np.diag(cov)
            perr[free] = np.where(d>0,np.sqrt(np.abs(d)),np.nan)
        except np.linalg.LinAlgError:
            pass

    out = Table()
    for i,n in enumerate(PARNAMES+(['dav'] if diffred else [])):
        out[n] = [best[i]]
        out[n+'err'] = [perr[i]]
        out[n+'_fixed'] = [i in fixvals]
    out['age'] = 10**out['logage']
    out['ageerr'] = out['age']*np.log(10)*out['logageerr']
    out['distance'] = 10**((out['distmod']+5)/5)/1e3
    out['fcluster'] = fc
    out['fbinary'] = like.fbinary if binaries else np.nan
    out['f2'] = like.f2 if grid2 is not None else np.nan
    out['nmember'] = fc*len(phot)
    out['lnlike'] = lnlmax
    out['lnprior'] = lnprior(best,pri)
    out['nstars'] = len(phot)
    out['nstart'] = nstartused
    if mcmc:
        out['median'] = [lp(_full(med,free,fixvals))]
    like.result = out
    like.cov = cov
    like.free = free
    return out,like


def _best_cells(score,grids,n):
    """
    Starting points from a coarse-scan score cube.

    Parameters
    ----------
    score : numpy.ndarray, shape (nage, nmetal, nav, nmu)
       Score in each cell (lower is better).
    grids : list of 4 arrays
       Grid values of log age, [M/H], A_V and distance modulus.
    n : int
       Number of (age, metal) cells to take.

    Returns
    -------
    starts : list of lists
       [logage, metal, A_V, distmod] with the best (A_V, distmod) for each of
       the n best (age, metal) cells; cells with no finite score are skipped.
    """
    cell = score.reshape(score.shape[0],score.shape[1],-1)
    cellbest = np.min(cell,axis=2)
    out = []
    for o in np.argsort(cellbest,axis=None)[:n]:
        i,j = np.unravel_index(o,cellbest.shape)
        if not np.isfinite(cellbest[i,j]):
            continue
        k,l = np.unravel_index(np.argmin(cell[i,j]),score.shape[2:])
        out.append([grids[0][i],grids[1][j],grids[2][k],grids[3][l]])
    return out


class _CommonRange:
    """
    Age and metallicity range shared by two grids, for the parameter bounds
    of a two-population fit.

    Parameters
    ----------
    grid, grid2 : IsoGrid
       Grids of the first and second populations.
    metal2_offset : float
       [M/H] of the second population minus the first's (dex).

    Attributes
    ----------
    minage, maxage : float
       Common age range (years).
    minmetal, maxmetal : float
       Common range of the first population's [M/H] (dex).
    """

    def __init__(self,grid,grid2,metal2_offset=0.0):
        self.minage = max(grid.minage,grid2.minage)
        self.maxage = min(grid.maxage,grid2.maxage)
        self.minmetal = max(grid.minmetal,grid2.minmetal-metal2_offset)
        self.maxmetal = min(grid.maxmetal,grid2.maxmetal-metal2_offset)


def _bounds(free,grid,eps=1e-4):
    """
    Lower and upper bounds of the free parameters.

    Parameters
    ----------
    free : numpy.ndarray of int
       Indices of the free parameters in [logage, metal, ext, distmod, dav].
    grid : IsoGrid
       Isochrone grid (sets the age and metallicity range).
    eps : float, optional
       Margin inside the grid edges.  Default 1e-4.

    Returns
    -------
    lo, hi : numpy.ndarray
       Bounds of the free parameters (A_V >= 0, 0 <= dav <= 3, distance
       modulus unbounded).
    """
    lo = np.array([np.log10(grid.minage)+eps,grid.minmetal+eps,0.0,-np.inf,0.0])[free]
    hi = np.array([np.log10(grid.maxage)-eps,grid.maxmetal-eps,np.inf,np.inf,3.0])[free]
    return lo,hi


def _nudge_inside(x,free,grid,eps=1e-4):
    """
    Clip free parameters into their bounds.

    Parameters
    ----------
    x : array-like
       Values of the free parameters.
    free : numpy.ndarray of int
       Indices of the free parameters.
    grid : IsoGrid
       Isochrone grid.
    eps : float, optional
       Margin inside the grid edges.  Default 1e-4.

    Returns
    -------
    x : numpy.ndarray
       The clipped values.
    """
    lo,hi = _bounds(free,grid,eps)
    return np.clip(np.array(x,float),lo,hi)


def run_mcmc(like,best,free,fixvals,nwalkers=32,nsteps=2000,burn=None,verbose=False,priors=None):
    """
    Sample the posterior with emcee.

    Priors are flat inside the grid, with A_V >= 0.

    Parameters
    ----------
    like : MagLikelihood
       The likelihood.
    best : numpy.ndarray, shape (5,)
       Starting point (full internal vector); walkers start in a small ball
       around it.
    free : numpy.ndarray of int
       Indices of the free parameters.
    fixvals : dict
       {index: value} for the fixed parameters.
    nwalkers : int, optional
       Number of walkers (at least 2*ndim+2).  Default 32.
    nsteps : int, optional
       Steps per walker.  Default 2000.
    burn : int, optional
       Steps discarded as burn-in.  Default nsteps//2.
    verbose : bool, optional
       Show a progress bar and the autocorrelation times.  Default False.
    priors : dict, optional
       Gaussian priors from parse_priors, added to the log likelihood.
       Default None (flat priors).

    Returns
    -------
    samples : numpy.ndarray, shape (nsamples, nfree)
       Flattened chain after burn-in.
    lnp : numpy.ndarray, shape (nsamples,)
       Log probability of each sample.
    """
    import emcee
    ndim = len(free)
    nwalkers = max(nwalkers,2*ndim+2)
    def lnprob(theta):
        """Log posterior of the free parameters (flat priors plus any
        Gaussian priors)."""
        p = _full(theta,free,fixvals)
        ll = like.lnlike(p if like.diffred else p[:4])
        return ll+lnprior(p,pri) if np.isfinite(ll) else -np.inf
    pri = priors or {}
    scale = np.array([0.02,0.02,0.01,0.01,0.01])[free]
    p0 = best[free]+scale*np.random.randn(nwalkers,ndim)
    p0 = np.array([_nudge_inside(p,free,like.grid) for p in p0])
    sampler = emcee.EnsembleSampler(nwalkers,ndim,lnprob)
    sampler.run_mcmc(p0,nsteps,progress=verbose)
    if burn is None:
        burn = nsteps//2
    samples = sampler.get_chain(discard=burn,flat=True)
    lnp = sampler.get_log_prob(discard=burn,flat=True)
    if verbose:
        try:
            print('autocorrelation times:',sampler.get_autocorr_time(discard=burn,quiet=True))
        except Exception:
            pass
    return samples,lnp


def simulate_cluster(grid,names,logage,metal,av,distmod,nstars=2000,nfield=0,
                     maglim=None,errfun=None,binfrac=0.0,extdict=None,seed=None,dav=0.0):
    """
    Make a synthetic cluster catalog for tests.

    Stars are drawn from the isochrone's IMF (via INT_IMF, phases 1-7),
    shifted by distance and extinction, optionally combined with unresolved
    binaries (equal-ish mass ratio drawn uniformly 0.1-1), perturbed by the
    errors from errfun(mag) -> sigma, cut at maglim in the first band, and
    mixed with nfield uniform field stars over the same box.  dav>0 gives
    each star its own A_V drawn from N(av, dav) (clipped at 0).

    Parameters
    ----------
    grid : IsoGrid
       Isochrone grid.
    names : list of str
       Isochrone photometric columns to simulate.
    logage : float
       log10 of the age in years.
    metal : float
       Metallicity [M/H] (dex).
    av : float
       Extinction A_V (mag).
    distmod : float
       Distance modulus (mag).
    nstars : int, optional
       Number of members in the catalog (after the magnitude cut).
       Default 2000.
    nfield : int, optional
       Number of field stars.  Default 0.
    maglim : float or list, optional
       Faint limit per band (observed magnitude).  Default: none.
    errfun : callable, optional
       errfun(m1) -> sigma (mag) as a function of the first-band magnitude,
       used for every band.  Default 0.003 + 0.02*10**(0.4*(m1-maglim[0])),
       capped at 0.3.
    binfrac : float, optional
       Fraction of unresolved binaries.  Default 0.
    extdict : dict, optional
       Extinction coefficients A_band/A_V.  Default: the grid's.
    seed : int, optional
       Random seed.
    dav : float, optional
       Gaussian spread of A_V among members (mag).  Default 0.

    Returns
    -------
    cat : astropy.table.Table
       One column per band, a NAME_ERR column per band, and MEMBER (bool).
       Members come first, then field stars.
    """
    rng = np.random.default_rng(seed)
    iso = grid(10**logage,metal,names=names)
    d = iso.data
    mini = np.asarray(d['MINI'],float)
    imf = np.maximum.accumulate(np.asarray(d['INT_IMF'],float))
    mags = np.vstack([np.asarray(d[n],float) for n in names]).T
    if extdict is None:
        extdict = grid._extdict
    R = lk.extcoef(extdict,names)
    if maglim is None:
        maglim = [np.inf]*len(names)
    maglim = np.broadcast_to(np.asarray(maglim,float),(len(names),))
    # Default errors: driven by the first-band magnitude (as for a catalog
    # selected in one band), 0.02 mag at its faint limit.
    if errfun is None:
        ref = maglim[0] if np.isfinite(maglim[0]) else 20.0
        errfun = lambda m1: np.minimum(0.003+0.02*10**(0.4*(m1-ref)),0.3)

    def draw(n):
        """Draw n single stars from the IMF: initial masses and magnitudes."""
        u = rng.uniform(imf[0],imf[-1],n)
        m1 = np.interp(u,imf,mini)
        ph = np.vstack([np.interp(m1,mini,mags[:,j]) for j in range(len(names))]).T
        return m1,ph
    out = []
    ntot = 0
    while ntot<nstars:
        n = 4*nstars
        m1,ph = draw(n)
        if binfrac>0:
            isb = rng.uniform(size=n)<binfrac
            q = rng.uniform(0.1,1.0,n)
            m2 = np.clip(q*m1,mini[0],None)
            ph2 = np.vstack([np.interp(m2,mini,mags[:,j]) for j in range(len(names))]).T
            comb = -2.5*np.log10(10**(-0.4*ph)+10**(-0.4*ph2))
            ph = np.where(isb[:,None],comb,ph)
        avs = np.clip(av+dav*rng.standard_normal(n),0,None) if dav>0 else np.full(n,av)
        ph = ph+distmod+avs[:,None]*R
        sig = np.repeat(errfun(ph[:,0])[:,None],len(names),axis=1)
        obs = ph+sig*rng.standard_normal(ph.shape)
        # stars far below the limit cannot scatter in (keeps the error model sane)
        ok = np.all(obs<=maglim,axis=1) & np.all(ph<=maglim+1.0,axis=1)
        out.append(np.hstack([obs[ok],sig[ok]]))
        ntot += ok.sum()
    arr = np.vstack(out)[:nstars]
    member = np.ones(len(arr),bool)
    if nfield>0:
        lo = arr[:,:len(names)].min(axis=0)
        hi = arr[:,:len(names)].max(axis=0)
        # uniform in (first band, colors)
        m0 = rng.uniform(lo[0],hi[0],nfield)
        cols = [m0]
        for j in range(1,len(names)):
            c = arr[:,0]-arr[:,j]
            cols.append(m0-rng.uniform(c.min()-0.3,c.max()+0.3,nfield))
        fph = np.vstack(cols).T
        fsig = np.repeat(errfun(fph[:,0])[:,None],len(names),axis=1)
        arr = np.vstack([arr,np.hstack([fph,fsig])])
        member = np.concatenate([member,np.zeros(nfield,bool)])
    tab = Table()
    for j,n in enumerate(names):
        tab[n] = arr[:,j]
        tab[n+'_ERR'] = arr[:,len(names)+j]
    tab['MEMBER'] = member
    return tab
