#!/usr/bin/env python

"""ISOCHRONE.PY - Isochrone and isochrone grid classes

"""

__authors__ = 'David Nidever <dnidever@montana.edu?'
__version__ = '20210920'  # yyyymmdd

import os
import numpy as np
from glob import glob
from astropy.table import Table
from astropy.io import fits
from scipy.interpolate import interp1d
from dlnpyutils import utils as dln
import copy
from . import extinction,utils


def load(files=None):
    """ Load all the default isochrone files."""
    if files is None:
        ddir = utils.datadir()
        files = glob(ddir+'parsec_grid.fits.gz')
        files.sort()
        nfiles = len(files)
        if nfiles==0:
            raise Exception("No default isochrone files found in "+ddir)
    else:
        files = [files]
    iso = []
    for f in files:
        iso.append(Table.read(f))
    if len(iso)==1: iso=iso[0]
    
    # Index
    grid = IsoGrid(iso)
    
    return grid

def isointerp2(iso1,iso2,frac,photnames=None,minlabel=1,maxlabel=7,verbose=False):
    """ Interpolate between two isochrones."""
    # frac: fractional distance for output isochrone
    #  0 is close to iso1 and 1 is close to iso2

    niso1 = len(iso1)
    niso2 = len(iso2)
    label1 = np.unique(iso1['LABEL'])
    label2 = np.unique(iso2['LABEL'])    
    age1 = iso1['AGE'][0]
    metal1 = iso1['METAL'][0]
    age2 = iso2['AGE'][0]
    metal2 = iso2['METAL'][0]    

    isominimax1 = np.max(iso1['MINI'])
    isominimax2 = np.max(iso2['MINI'])
    intimfmax1 = np.max(iso1['INT_IMF'])
    intimfmax2 = np.max(iso2['INT_IMF'])    

    # max MINI for the output isochrone
    isominimax = isominimax1*(1-frac)+isominimax2*frac
    
    # Use MINI, original mass

    # get unique MINI values between the two isochrones
    #mini = np.concatenate((iso1['MINI'].data,iso2['MINI']))
    #mini = np.unique(mini)
        
    # Maybe interpolate different star type "labels" separately
    # 1-9
    # 1: main sequence
    # 2: subgiant branch (Hertzsprung gap)
    # 3: red giant branch
    # 4: horizontal branch
    # 5:  sometimes "missing" 
    # 6:  sometimes "missing"
    # 7: AGB
    # 8: TAGB
    # 9: WD (often only one point)

    # Descriptions from CMD website
    #   http://stev.oapd.inaf.it/cmd_3.5/faq.html
    # 0 = PMS, pre main sequence
    # 1 = MS, main sequence
    # 2 = SGB, subgiant branch, or Hertzsprung gap for more intermediate+massive stars
    # 3 = RGB, red giant branch, or the quick stage of red giant for intermediate+massive stars
    # 4 = CHEB, core He-burning for low mass stars, or the very initial stage of CHeB for intermediate+massive stars
    # 5 = still CHEB, the blueward part of the Cepheid loop of intermediate+massive stars
    # 6 = still CHEB, the redward part of the Cepheid loop of intermediate+massive stars
    # 7 = EAGB, the early asymptotic giant branch, or a quick stage of red giant for massive stars
    # 8 = TPAGB, the thermally pulsing asymptotic giant branch
    # 9 = post-AGB (in preparation!)
    #     
    # can do 1-3 together
    # sometimes 5+6 are "missing"
    # 

    # if a phase is missing in ONE of the isochrones then drop it from the output one as well

    # for isochrones of the SAME age, you should be able to use "mass" as the independent variable
    # to interpolate things

    # the points line up REALLY well on the MINI vs. INT_IMF plot

    # get unique MINI values between the two isochrones
    #mini = np.concatenate((iso1['MINI'].data,iso2['MINI']))
    #mini = np.unique(mini)

    # MINI values for isochrones of the same age are quite similar, sometimes one will have a couple extra points

    if photnames is None:
        colnames = np.char.array(iso1.colnames)
        photind, = np.where((colnames.find('MAG')>-1) & (colnames.find('_')>-1))
        photnames = list(colnames[photind])
    interpnames = ['INT_IMF','MASS','LOGTE','LOGL','LOGG']+photnames

    # Initialize the output catalog
    nout = int(1.5*np.max([niso1,niso2]))
    out = Table()
    out['AGE'] = np.zeros(nout,float)+(age1*(1-frac)+age2*frac)
    out['METAL'] = metal1*(1-frac)+metal2*frac
    out['MINI'] = 0.0
    out['INT_IMF'] = 0.0
    out['MASS'] = 0.0
    out['LOGTE'] = 0.0
    out['LOGL'] = 0.0
    out['LOGG'] = 0.0            
    out['LABEL'] = -1
    for n in photnames:
        out[n] = 0.0
    
    # Label loop
    count = 0
    for l in np.arange(minlabel,maxlabel+1):
        lab1 = iso1['LABEL']==l
        nlab1 = np.sum(lab1)
        lab2 = iso2['LABEL']==l
        nlab2 = np.sum(lab2)
        # both must have this label
        if nlab1==0 or nlab2==0:
            continue
        if verbose:
            print('Label=%d, N1=%d, N2=%d' % (l,nlab1,nlab2))
        # Multiple data points to interpolate
        if nlab1>1 and nlab2>1:
            # match up the Mini values, they should be VERY similar
            # just use the one with the fewer number of points
            mini1 = iso1['MINI'][lab1].data
            mini1 /= isominimax1        
            mini1min = np.min(mini1)
            mini1max = np.max(mini1)
            xmini1 = (mini1-mini1min)/(mini1max-mini1min)  # scale MINI to 0 and 1
            mini2 = iso2['MINI'][lab2].data
            mini2 /= isominimax2        
            mini2min = np.min(mini2)
            mini2max = np.max(mini2)
            xmini2 = (mini2-mini2min)/(mini2max-mini2min)  # scale MINI to 0 and 1
            # need to scale by the maximum mini

            # Use the XMINI values with the largest number of points
            if nlab1>nlab2:
                xmini = xmini1
                dointerp1 = False
            else:
                xmini = xmini2
                dointerp1 = True
            nxmini = len(xmini)
            

            #if nlab1<nlab2:
            #    mini = mini1
            #else:
            #    mini = mini2
            ## make sure we are in the range for both MINI arrays
            #gd, = np.where( (mini>=np.min(mini1)) & (mini<=np.max(mini1)) &
            #                (mini>=np.min(mini2)) & (mini<=np.max(mini2)))
            #mini = mini[gd]
            #nmini = len(mini)


            # Interpolate the min and max "scaled" MINI value for the requested isochrone
            # then take the mini array with the largest number of points and "scale" this
            # (from min/max value) for all three sets

            # min/max MINI values for output isochrone
            minimin = mini1min*(1-frac)+mini2min*frac
            minimax = mini1max*(1-frac)+mini2max*frac
            mini = xmini*(minimax-minimin)+minimin
            # now scale up by "global" isochrone MINI maximum
            mini *= isominimax
        
            # Interpolate each using the mini
            #out['MINI'][count:count+nmini] = mini*maxmini
            out['MINI'][count:count+nxmini] = mini
            for n in interpnames:
                kind = 'quadratic'
                #if nlab1<3 or nlab2<3: kind='linear'
                #data1 = interp1d(mini1,iso1[n][lab1],kind=kind)(mini)
                #data2 = interp1d(mini2,iso2[n][lab2],kind=kind)(mini)
                if nlab1<3 or nlab2<3: kind='linear'
                if dointerp1:
                    data1 = interp1d(xmini1,iso1[n][lab1],kind=kind)(xmini)
                    data2 = iso2[n][lab2]
                else:
                    data1 = iso1[n][lab1]
                    data2 = interp1d(xmini2,iso2[n][lab2],kind=kind)(xmini)
                        
                # use linear interpolation to the value at FRAC
                data = data1*(1-frac)+data2*frac
                out[n][count:count+nxmini] = data
            out['LABEL'][count:count+nxmini] = l
            count += nxmini


        # Single data point, often for label=9, WD
        else:
            uselab1, = np.where(lab1)
            uselab2, = np.where(lab2)
            # take middle point
            if len(uselab1)==1 and len(uselab2)>1:
                uselab2 = uselab2[len(uselab2)//2]
            elif len(uselab2)==1 and len(uselab1)>1:
                uselab1 = uselab1[len(uselab1)//2]
            out['MINI'][count] = iso1['MINI'][uselab1]*(1-frac)+iso2['MINI'][uselab2]*frac
            for n in interpnames:
                out[n][count] = iso1[n][uselab1]*(1-frac)+iso2[n][uselab2]*frac
            out['LABEL'][count] = l
            count += 1
        
    # Trim extra elements
    out = out[out['LABEL']>-1]
    
    return out
    
    
def isointerp(grid,age,metal,names=None,minlabel=1,maxlabel=7,verbose=False):
    """ Interpolate isochrones."""
    # Input isochrone grid and desired age/metal

    # Get closest neighbors
    # Ages
    #  check for exact match
    if age in grid.ages:
        loaind = dln.first_el(np.where(grid.ages==age)[0])
        hiaind = None
        loage = grid.ages[loaind]
    else:
        loaind, = np.where(grid.ages <= age)
        hiaind, = np.where(grid.ages > age)
        nhiaind = len(hiaind)
        if nhiaind>0:
            loaind = np.max(loaind)
            hiaind = np.min(hiaind)
        if nhiaind==0:  # at upper edge
            loaind, = np.where(grid.ages < age)
            loaind = np.max(loaind)
            hiaind, = np.where(grid.ages >= age)
            hiaind = np.max(hiaind)
        loage = grid.ages[loaind]
        hiage = grid.ages[hiaind]
    # Metals
    #  check for exact match
    if metal in grid.metals:
        lomind = dln.first_el(np.where(grid.metals==metal)[0])
        himind = None
        lometal = grid.metals[lomind]
    else:
        lomind, = np.where(grid.metals <= metal)
        himind, = np.where(grid.metals > metal)
        nhimind = len(himind)
        if nhimind>0:
            lomind = np.max(lomind)
            himind = np.min(himind)
        if nhimind==0:  # at upper edge
            lomind, = np.where(grid.metals < metal)
            lomind = np.max(lomind)
            himind, = np.where(grid.metals >= metal)
            himind = np.max(himind)
        lometal = grid.metals[lomind]
        himetal = grid.metals[himind]            
        
    # Now do the interpolation
    if hiaind is None:
        nages = 1
    else:
        nages = 2
    if himind is None:
        nmetals = 1
    else:
        nmetals = 2
        
    # Interpolate in age first
    #-------------------------
    # two ages
    if nages==2:
        # Two metallicities
        if himind is not None:
            # low metallicity
            if verbose:
                print('Interpolating between ages for low metallicity (%6.3f): %6.2e and %6.2e' % (lometal,loage,hiage))
            iso1 = grid._data[grid._index[grid._ind2ind1[loaind,lomind]]]
            iso2 = grid._data[grid._index[grid._ind2ind1[hiaind,lomind]]]
            frac = (np.log10(age)-np.log10(loage))/(np.log10(hiage)-np.log10(loage))  # interpolate in log(age)
            isolom = isointerp2(iso1,iso2,frac,names,minlabel=minlabel,maxlabel=maxlabel,verbose=verbose)
            # high metallicity
            if verbose:
                print('Interpolating between ages for high metallicity (%6.3f): %6.2e and %6.2e' % (himetal,loage,hiage))        
            iso1 = grid._data[grid._index[grid._ind2ind1[loaind,himind]]]
            iso2 = grid._data[grid._index[grid._ind2ind1[hiaind,himind]]]
            frac = (np.log10(age)-np.log10(loage))/(np.log10(hiage)-np.log10(loage))  # interpolate in log(age)
            isohim = isointerp2(iso1,iso2,frac,names,minlabel=minlabel,maxlabel=maxlabel,verbose=verbose)
        # Single metallicity
        else:
            if verbose:
                print('Interpolating between ages for metallicity (%6.3f): %6.2e and %6.2e' % (lometal,loage,hiage))
            iso1 = grid._data[grid._index[grid._ind2ind1[loaind,lomind]]]
            iso2 = grid._data[grid._index[grid._ind2ind1[hiaind,lomind]]]
            frac = (np.log10(age)-np.log10(loage))/(np.log10(hiage)-np.log10(loage))  # interpolate in log(age)
            isolom = isointerp2(iso1,iso2,frac,names,minlabel=minlabel,maxlabel=maxlabel,verbose=verbose)
    # Single age, two metallicities
    else:
        isolom = grid._data[grid._index[grid._ind2ind1[loaind,lomind]]]
        isohim = grid._data[grid._index[grid._ind2ind1[loaind,himind]]]
            
    # Interpolate in metallicity
    #---------------------------
    if himind is not None:
        if verbose:
            print('Interpolating between metallicites for age (%6.2e): %6.3f and %6.3f' % (age,lometal,himetal))
        frac = (metal-lometal)/(himetal-lometal)
        iso = isointerp2(isolom,isohim,frac,names,minlabel=minlabel,maxlabel=maxlabel,verbose=verbose)
    else:
        iso = isolom

    # Return an Isochrone object
    iso = Isochrone(iso)
    
    return iso


def isopdf(data):
    # PDF, probability distribution function
    # int_IMF, which is the integral of the IMF under consideration (as selected in the form, in number of stars,
    # and normalised to a total mass of 1 Msun) from 0 up to the current M_ini. Differences between 2 values of
    # int_IMF give the absolute number of stars occupying that isochrone section per unit mass of stellar
    # population initially born, as expected for the selected IMF.
    ndata = len(data)
    pdf = np.maximum(np.diff(data['INT_IMF'].data),0.0)   # 1e-8
    pdf = np.hstack((0.0, pdf))
    # Create normalized index array (from 0-1)
    indx = np.arange(ndata).astype(float)/(ndata-1)
    # Create cumulative distribution function
    cdf = np.cumsum(pdf)
    cdf /= np.max(cdf)
    return pdf,cdf
    
def smoothsynth2(iso1,iso2,totmass,photnames=None,verbose=False):
    """ Create synthetic stellar population that smoothly covers
        between two isochrones """

    minlabel = np.min(np.concatenate((iso1['LABEL'],iso2['LABEL'])))
    maxlabel = np.max(np.concatenate((iso1['LABEL'],iso2['LABEL'])))
    
    age1 = iso1['AGE'][0]
    metal1 = iso1['METAL'][0]
    age2 = iso2['AGE'][0]
    metal2 = iso2['METAL'][0]
    dt = iso1.data.dtype

    # Total mass input, figure out the number of stars we expect
    # for our stellar mass range
    nstars = np.ceil((np.max(iso1['INT_IMF'])-np.min(iso1['INT_IMF']))*totmass)

    if photnames is None:
        colnames = np.char.array(iso1.colnames)
        photind, = np.where((colnames.find('MAG')>-1) & (colnames.find('_')>-1))
        photnames = list(colnames[photind])
    interpnames = ['AGE','METAL','MINI','INT_IMF','MASS','LOGTE','LOGL','LOGG']+photnames

    # Label loop
    pdf1,cdf1 = isopdf(iso1)
    outlist = []
    for l in range(minlabel,maxlabel+1):
        lab1 ,= np.where(iso1['LABEL']==l)
        nlab1 = len(lab1)
        lab2, = np.where(iso2['LABEL']==l)
        nlab2 = len(lab2)
        # both must have this label
        if nlab1==0 or nlab2==0:
            continue
        if verbose:
            print('Label=%d, N1=%d, N2=%d' % (l,nlab1,nlab2))

        # Add next point so there are no gaps between labels
        if l<maxlabel:
            lab1 = np.hstack((lab1,lab1[-1]+1))
            lab2 = np.hstack((lab2,lab2[-1]+1))
            nlab1 = len(lab1)
            nlab2 = len(lab2)
            
        # Only one point, get previous point
        if nlab1==1 and l==maxlabel:
            lab1 = np.hstack((lab1[0]-1,lab1))
            lab2 = np.hstack((lab2[0]-1,lab2))
            nlab1 = len(lab1)
            nlab2 = len(lab2)

        # Number of stars for this label
        nstars_label = int(np.sum(pdf1[lab1])*totmass)
        frac = np.random.rand(nstars_label)
            
        # Get scaled indexes
        pdf_label = pdf1[lab1]
        pdf_label = np.hstack((0.0, pdf_label))
        pindx = np.arange(len(pdf_label)).astype(float)/len(pdf_label)
        cdf_label = np.cumsum(pdf_label)
        cdf_label /= np.max(cdf_label)
        rnd = np.random.rand(nstars_label)
        newindx = interp1d(cdf_label,pindx)(rnd)

        # Normalized indices for iso1 and iso2
        indx1 = np.arange(nlab1).astype(float)/(nlab1-1)
        indx2 = np.arange(nlab2).astype(float)/(nlab2-1)
            
        out1 = np.zeros(nstars_label,dtype=dt)
        for n in interpnames:
            kind = 'quadratic'
            if nlab1<3 or nlab2<3: kind='linear'
            data1 = interp1d(indx1,iso1[n][lab1],kind=kind)(newindx)
            data2 = interp1d(indx2,iso2[n][lab2],kind=kind)(newindx)             
            # use linear interpolation to the value at FRAC
            data = data1*(1-frac)+data2*frac
            out1[n] = data
        out1['LABEL'] = l
        outlist.append(out1)

    # Stack all of the label tables
    out = np.hstack(outlist)
    out = Table(out)

    return out


    
def smoothsynth(isolist,totmass,photnames=None,verbose=False):
    """ Create synthetic stellar population that smoothly covers
        between two or 4 isochrones """
    # the ordering in the list is not important

    niso = len(isolist)
    if niso != 2 and niso != 4:
        raise ValueError('isolist must have 2 or 4 isochrones')

    minlabel = np.min(np.concatenate([s['LABEL'] for s in isolist]))
    # use lowest of the maximum labels across the isochrones
    maxlabel = np.min([np.max(s['LABEL']) for s in isolist])

    ages = [s['AGE'][0] for s in isolist]
    metals = [s['METAL'][0] for s in isolist]
    uages = np.unique(np.round(ages,5))
    umetals = np.unique(np.round(metals,5))
    lage = np.min(uages)  # low value
    hage = np.max(uages)  # high value
    dage = hage-lage
    if dage <= 0: dage=1
    lmetal = np.min(umetals)
    hmetal = np.max(umetals)
    dmetal = hmetal-lmetal
    if dmetal <= 0: dmetal = 1
    # age/metal index, 0 or 1 depending if it is on the lower or upper end
    ageindex = [int(np.round((a-lage)/dage)) for a in ages]
    metalindex = [int(np.round((m-lmetal)/dmetal)) for m in metals]
    
    if niso==2:
        if len(uages) != 2 and len(umetals) != 2:
            raise ValueError('Two isochrones input.  Need either two different ages and/or two differental metals')
    else:
        if len(uages) != 2 or len(umetals) != 2:
            print(uages)
            print(umetals)
            raise ValueError('Four isochrones input.  Need two different ages and two different metals')
    
    iso1 = isolist[0]
    iso2 = isolist[1]
    if niso==4:
        iso3 = isolist[2]
        iso4 = isolist[3]
    dt = iso1.data.dtype

    # Total mass input, figure out the number of stars we expect
    # for our stellar mass range
    nstars = np.ceil((np.max(iso1['INT_IMF'])-np.min(iso1['INT_IMF']))*totmass)

    if photnames is None:
        colnames = np.char.array(iso1.colnames)
        photind, = np.where((colnames.find('MAG')>-1) & (colnames.find('_')>-1))
        photnames = list(colnames[photind])
    interpnames = ['AGE','METAL','MINI','INT_IMF','MASS','LOGTE','LOGL','LOGG']+photnames

    # Label loop
    pdf1,cdf1 = isopdf(iso1)
    outlist = []
    for l in range(minlabel,maxlabel+1):
        lab1 ,= np.where(iso1['LABEL']==l)
        nlab1 = len(lab1)
        lab2, = np.where(iso2['LABEL']==l)
        nlab2 = len(lab2)
        nlab = np.array([nlab1,nlab2])
        if niso==4:
            lab3 ,= np.where(iso3['LABEL']==l)
            nlab3 = len(lab3)
            lab4, = np.where(iso4['LABEL']==l)
            nlab4 = len(lab4)
            nlab = np.array([nlab1,nlab2,nlab3,nlab4])
            
        # all must have this label
        if np.min(nlab)==0:
            continue
        if verbose:
            if niso==2:
                print('Label={:d}, N1={:d}, N2={:d}'.format(l,nlab1,nlab2))
            else:
                print('Label={:d}, N1={:d}, N2={:d}, N3={:d}, N4={:d}'.format(l,nlab1,nlab2,nlab3,nlab4))

        # Add next point so there are no gaps between labels
        if l<maxlabel:
            lab1 = np.hstack((lab1,lab1[-1]+1))
            lab2 = np.hstack((lab2,lab2[-1]+1))
            nlab1 = len(lab1)
            nlab2 = len(lab2)
            if niso==4:
                lab3 = np.hstack((lab3,lab3[-1]+1))
                lab4 = np.hstack((lab4,lab4[-1]+1))
                nlab3 = len(lab3)
                nlab4 = len(lab4)
            
        # Only one point, get previous point
        if nlab1==1 and l==maxlabel:
            lab1 = np.hstack((lab1[0]-1,lab1))
            lab2 = np.hstack((lab2[0]-1,lab2))
            nlab1 = len(lab1)
            nlab2 = len(lab2)
            if niso==4:
                lab3 = np.hstack((lab3[0]-1,lab3))
                lab4 = np.hstack((lab4[0]-1,lab4))
                nlab3 = len(lab3)
                nlab4 = len(lab4)

        # Number of stars for this label
        try:
            nstars_label = int(np.sum(pdf1[lab1])*totmass)
        except:
            print('smoothsynth error')
            import pdb; pdb.set_trace()
            
        # Get scaled indexes
        pdf_label = pdf1[lab1]
        pdf_label = np.hstack((0.0, pdf_label))
        pindx = np.arange(len(pdf_label)).astype(float)/len(pdf_label)
        cdf_label = np.cumsum(pdf_label)
        cdf_label /= np.max(cdf_label)
        rnd = np.random.rand(nstars_label)
        newindx = interp1d(cdf_label,pindx)(rnd)

        # Normalized indices for iso1 and iso2
        indx1 = np.arange(nlab1).astype(float)/(nlab1-1)
        indx2 = np.arange(nlab2).astype(float)/(nlab2-1)
        if niso==4:
            indx3 = np.arange(nlab3).astype(float)/(nlab3-1)
            indx4 = np.arange(nlab4).astype(float)/(nlab4-1)

        # Weights
        if niso==2:
            frac = np.random.rand(nstars_label)
        else:
            afrac = np.random.rand(nstars_label)
            mfrac = np.random.rand(nstars_label)
            # create weights dictionaries
            awt = {0:afrac,1:(1-afrac)}
            mwt = {0:mfrac,1:(1-mfrac)}
            # if it's on the lower side then it gets frac,
            #  if on the upper side (1-frac)
            w1 = awt[ageindex[0]] * mwt[metalindex[0]]
            w2 = awt[ageindex[1]] * mwt[metalindex[1]]
            w3 = awt[ageindex[2]] * mwt[metalindex[2]]
            w4 = awt[ageindex[3]] * mwt[metalindex[3]]
            # total weights are already 1
            
        out1 = np.zeros(nstars_label,dtype=dt)
        for n in interpnames:
            kind = 'quadratic'
            if np.min(nlab)<3: kind='linear'
            #try:
            data1 = interp1d(indx1,iso1[n][lab1],kind=kind)(newindx)
            data2 = interp1d(indx2,iso2[n][lab2],kind=kind)(newindx)
            #except:
            #    print('smoothsynth problem')
            #    import pdb; pdb.set_trace()
            # use linear interpolation to the value at FRAC
            if niso==2:
                data = data1*(1-frac)+data2*frac
            else:
                data3 = interp1d(indx3,iso3[n][lab3],kind=kind)(newindx)
                data4 = interp1d(indx4,iso4[n][lab4],kind=kind)(newindx)
                data = w1*data1 + w2*data2 + w3*data3 + w4*data4
            out1[n] = data
        out1['LABEL'] = l
        outlist.append(out1)

    # Stack all of the label tables
    out = np.hstack(outlist)
    out = Table(out)
    
    return out


# Maybe make separate Iso class for the single isochrones

class Isochrone:
    def __init__(self,iso,extdict=None):
        self._age = np.min(iso['AGE'].data)
        self._metal = np.min(iso['METAL'].data)
        self._distmod = 0.0
        self._ext = 0.0
        
        self._data = copy.deepcopy(iso)
        # make sure the data are properly sorted by MINI
        self._data.sort('MINI')
        self.ndata = len(iso)
        self._origdata = iso
        
        # Photometric bands
        colnames = np.char.array(iso.colnames)
        photind, = np.where((colnames.find('MAG')>-1) & (colnames.find('_')>-1))
        photnames = list(colnames[photind])
        self._bands = photnames

        # Extinction dictionary
        if extdict is not None:
            self._extdict = extdict
        else:
            extdict,exttab = extinction.load()
            self._extdict = extdict
            self._exttab = exttab
        
    def __call__(self,distmod=None,ext=None,maxlabel=None):
        """ Return an isochrone with a given distance modulus and extinction."""
        out = self.copy()
        # Label limit
        if maxlabel is not None:
            gd, = np.where(out.data['LABEL']<=maxlabel)
            out._data = out.data[gd]
            out.ndata = len(gd)
            
        # Add distance modulus
        if distmod is not None:
            for n in self.bands:
                out[n] += distmod
        # Add extinction
        if ext is not None:
            pass
        
        return out

    def __repr__(self):
        """ String representation."""
        out = self.__class__.__name__+'\n'
        out += 'Age = %8.3e years\n' % self.age
        out += 'Metallicity = %6.3f\n' % self.metal
        out += 'Distance Modulus = %6.3f\n' % self.distmod
        out += 'Extinction = %6.3f\n' % self.ext
        out += 'Nbands = %d' % len(self.bands)
        return out 

    def __len__(self):
        return len(self._data)

    @property
    def size(self):
        return len(self._data)

    @property
    def shape(self):
        return (len(self._data),)
    
    def __setitem__(self,index,data):
        self._data[index] = data
    
    def __getitem__(self,index):
        return self._data[index]
    
    @property
    def data(self):
        """ Return the data."""
        return self._data
    
    @property
    def distmod(self):
        """ Return the distance modulus."""
        return self._distmod

    @distmod.setter
    def distmod(self,distm):
        """ Set the distance modulus."""
        if distm != self.distmod:
            diffdistmod = distm-self._distmod
            for n in self.bands:
                self._data[n] += diffdistmod
            self._distmod = distm
            
    @property
    def distance(self):
        """ Return the distance in kpc."""
        return 10**(self.distmod*0.2+1.0)/1e3

    @property
    def ext(self):
        """ Return the A(V) extinction."""
        return self._ext

    @ext.setter
    def ext(self,extin):
        """ Set the extinction."""
        newdata = self._origdata.copy()
        # Extinct it
        newdata = extinction.extinct(newdata,extin,extdict=self._extdict,isonames=self.bands)
        self._data = newdata
        self._data.sort('MINI')  # make sure they are sorted right
        # Set the distance modulus
        distm = copy.deepcopy(self._distmod)
        self._distmod = 0.0
        self.distmod = distm
        self._ext = extin
        
    @property
    def extinction(self):
        """ Return the A(V) extinction.  Convenience function."""
        return self.ext 
    @property
    def age(self):
        """ Return the age."""
        return self._age

    @property
    def metal(self):
        """ Return the metallicity."""
        return self._metal

    @property
    def colnames(self):
        """ Return the isochrone data column names."""
        return self.data.colnames
    
    @property
    def bands(self):
        """ Return the list of bands."""
        return self._bands

    def synth(self,nstars=None,totmass=None,minlabel=1,maxlabel=8,bands=None,minmass=0,
              maxmass=1000,columns=['AGE','METAL','MINI','MASS','LOGTE','LOGL','LOGG','LABEL']):
        """ Create synthetic population."""
    
        if bands is None:
            bands = self.bands

        # By default use 1000 stars
        if nstars is None and totmass is None:
            nstars = 1000

        lab = ((self._data['LABEL']>=minlabel) & (self._data['LABEL']<=maxlabel))
        data = self._data[lab]

        ## Mass cuts
        massind, = np.where((data['MINI'] >= minmass) & (data['MINI'] <= maxmass))
        data = data[massind]
        ndata = len(data)
        if ndata==0:
            raise ValueError('No isochrone points left after mass cut')

        # Total mass input, figure out the number of stars we expect
        # for our stellar mass range
        if nstars is None and totmass is not None:
            nstars = np.ceil((np.max(data['INT_IMF'])-np.min(data['INT_IMF']))*totmass)
            
        # Initialize the output catalog
        out = Table()
        out['AGE'] = np.zeros(int(nstars),float)
        for c in columns:
            if c != 'AGE':
                out[c] = 0.0
        for n in bands:  # bands to interpolate
            out[n] = 0.0        

        # PDF, probability distribution function
        # int_IMF, which is the integral of the IMF under consideration (as selected in the form, in number of stars,
        # and normalised to a total mass of 1 Msun) from 0 up to the current M_ini. Differences between 2 values of
        # int_IMF give the absolute number of stars occupying that isochrone section per unit mass of stellar
        # population initially born, as expected for the selected IMF.
        pdf = np.maximum(np.diff(data['INT_IMF'].data),0.0)   # 1e-8
        pdf = np.hstack((0.0, pdf))
        
        # Create normalized index array (from 0-1)
        indx = np.arange(ndata).astype(float)/(ndata-1)
        # Create cumulative distribution function
        cdf = np.cumsum(pdf)
        cdf /= np.max(cdf)

        # Get the indices in the structure from the CDF
        #interp,cdf,indx,randomu(seed,nstars),newindx
        newindx = interp1d(cdf,indx)(np.random.rand(int(nstars)))
        
        # Interpolate all of the relevant columns
        for n in out.colnames:
            if n != 'INT_IMF':
                newval = interp1d(indx,data[n])(newindx)
                out[n] = newval

        return out
            
    @classmethod
    def read(cls,filename):
        """ Read in an isochrone file."""
        hdu = fits.open(filename)
        head = hdu[0].header
        data = Table(hdu[1].data)
        extdicttable = hdu[2].data
        extdict = {}
        for n in extdicttable.names:
            extdict[n] = extdicttable[n][0]
        age = head['AGE']
        metal = head['METAL']
        ext = head['EXT']
        distmod = head['DISTMOD']
        iso = Isochrone(data,extdict=extdict)
        iso.ext = ext
        iso.distmod = distmod
        return iso
        
    def write(self,filename):
        """ Write an isochrone to a file."""
        if os.path.exists(filename): os.remove(filename)
        hdu = fits.HDUList()
        hdu.append(fits.table_to_hdu(self._data))
        hdu[0].header['AGE'] = self.age
        hdu[0].header['METAL'] = self.metal
        hdu[0].header['EXT'] = self.ext
        hdu[0].header['DISTMOD'] = self.distmod
        extdict = list(self._extdict.items())
        extdicttable = Table()
        key,val = extdict[0]
        extdicttable[key] = np.zeros(1,float)+val
        for i in np.arange(1,len(extdict)):
            key,val = extdict[i]
            extdicttable[key] = val
        hdu.append(fits.table_to_hdu(extdicttable))
        hdu.writeto(filename,overwrite=True)
        hdu.close()
        
    def copy(self):
        """ Return a copy of self."""
        return copy.deepcopy(self)
    
    
class IsoGrid:

    def __init__(self,iso,extdict=None):
        # Change metallicity and age names for parsec
        if 'AGE' not in iso.colnames and 'LOGAGE' in iso.colnames:
            iso['AGE'] = 10**iso['LOGAGE'].copy()
        if 'METAL' not in iso.colnames and 'MH' in iso.colnames:
            iso['METAL'] = iso['MH']
        uages = np.unique(iso['AGE'].data)
        self._ages = uages
        self._nages = len(uages)
        self._agerange = [np.min(uages),np.max(uages)]
        umetals = np.unique(iso['METAL'].data)
        self._metals = umetals
        self._nmetals = len(umetals)
        self._metalrange = [np.min(umetals),np.max(umetals)]
        self._index = []
        self._data = iso

        # Photometric bands
        colnames = np.char.array(iso.colnames)
        photind, = np.where((colnames.find('MAG')>-1) & (colnames.find('_')>-1))
        photnames = list(colnames[photind])
        self._bands = photnames
        
        # Create the index
        index = []
        allages = []
        allmetals = []
        npoints = []
        ind2ind1 = np.zeros((len(uages),len(umetals)),int)
        count = 0
        ageindex = dln.create_index(iso['AGE'])
        for i,a in enumerate(uages):
            aind = ageindex['index'][ageindex['lo'][i]:ageindex['hi'][i]+1]
            mindex = dln.create_index(iso[aind]['METAL'])
            for j,m in enumerate(mindex['value']):
                mind = mindex['index'][mindex['lo'][j]:mindex['hi'][j]+1]
                ind = aind[mind]
                ind = ind[np.argsort(ind)]  # MAKE SURE they are SORTED!
                #ind, = np.where((iso['AGE']==a) & (iso['METAL']==m))
                # Sometimes there are still points that are out of order
                #dlabel = self._data[ind]['LABEL']
                index.append(ind)
                allages.append(a)
                allmetals.append(m)
                npoints.append(len(ind))
                ind2ind1[i,j] = count
                count += 1
        self._index = index
        self._allages = np.array(allages)
        self._allmetals = np.array(allmetals)
        self._npoints = np.array(npoints)
        self._ind2ind1 = ind2ind1
        
        # Extinction dictionary
        if extdict is not None:
            self._extdict = extdict
        else:
            extdict,exttab = extinction.load()
            self._extdict = extdict
            self._exttab = exttab
            
        
    def __repr__(self):
        """ Print out string representation."""
        s = repr(self.__class__)+'\n'
        s += '%d models [%d ages, %d metals]\n' % (len(self._allages),len(self.ages),len(self.metals))
        s += '%6.3e < Age < %6.3e years\n' % (self.minage,self.maxage)
        s += '%6.2f < Metal < %6.2f\n' % (self.minmetal,self.maxmetal)
        s += str(len(self.bands))+' bands: '+', '.join(self.bands)
        return s

    def __len__(self):
        """ Return the number of isochrones in the grid."""
        return self._nages*self._nmetals

    @property
    def size(self):
        """ Return the number of isochrones in the grid."""
        return self._nages*self._nmetals
    
    @property
    def shape(self):
        """ Return the grid shape."""
        return (self._nages,self._nmetals)

    def __getitem__(self, item):
        """ Get single isochrones with indexing or slicing."""

        # Single slice or integer
        #   make sure we have values for each dimension        
        if type(item) is not tuple:
            item = (item,0)
        if type(item[0]) is not int or type(item[1]) is not int:
            raise ValueError('Currently only single indexing is supported.  No slicing.')

        if item[0]>self._nages-1:
            raise IndexError('index '+str(item[0])+' is out of bounds for axis 0 with size '+str(self._nages))
        if item[1]>self._nmetals-1:
            raise IndexError('index '+str(item[1])+' is out of bounds for axis 1 with size '+str(self._nmetals))
        
        age = self.ages[item[0]]
        metal = self.metals[item[1]]
        return self(age,metal)
            
    @property
    def fast(self):
        """
        Precomputed interpolator for this grid.

        Built on first use (about 1 s for the PARSEC grid) and then reused.

        Returns
        -------
        fast : FastInterp
           Interpolator for labels 1-7.
        """
        if getattr(self,'_fast',None) is None:
            self._fast = FastInterp(self,minlabel=1,maxlabel=7)
        return self._fast

    def __call__(self,age,metal,ext=None,distmod=None,names=None,system=None,
                 closest=False,minlabel=1,maxlabel=7,fast=True,verbose=False):
        """
        Return the isochrone for an age and metallicity.

        Only evolutionary phases minlabel<=LABEL<=maxlabel are returned, for grid
        nodes as well as interpolated isochrones, so the model does not change
        discontinuously when a parameter lands exactly on a grid value.

        Parameters
        ----------
        age : float
           Age in years.
        metal : float
           Metallicity [M/H] (dex).
        ext : float, optional
           Extinction A_V (mag) to apply.  Default none.
        distmod : float, optional
           Distance modulus (mag) to apply.  Default none (absolute magnitudes).
        names : list of str, optional
           Photometric columns to return.  Default: all bands, or those of
           the given system.
        system : str, optional
           Photometric system name (e.g., 'GAIAEDR3') to select bands.
        closest : bool, optional
           Return the nearest grid isochrone instead of interpolating.
           Default False.
        minlabel, maxlabel : int, optional
           Evolutionary labels to keep.  Default 1-7.
        fast : bool, optional
           Use the precomputed FastInterp (default True; about 0.4 ms instead
           of 0.1 s per call).  False uses the original interpolation.
        verbose : bool, optional
           Print diagnostics.  Default False.

        Returns
        -------
        iso : Isochrone
           The isochrone, reddened and shifted if ext and distmod are given.

        Raises
        ------
        ValueError
           If age or metal is outside the grid, or no bands match system.
        """

        # Check that the requested values are inside our grid
        if age<self.agerange[0] or age>self.agerange[1] or metal<self.metalrange[0] or metal>self.metalrange[1]:
            raise ValueError('age=%6.3e metal=%6.2f is outside the isochrone grid. %6.3e<age<%6.3e, %6.2f<metal<%6.2f' %
                             (age,metal,self.agerange[0],self.agerange[1],self.metalrange[0],self.metalrange[1]))
            
        # The columns that we want
        if names is None and system is not None:
            nameind, = np.where(np.char.array(self.bands).find(system.upper())>-1)
            if len(nameind)==0:
                raise ValueError('Not photometric bands for system='+system)
            names = list(np.array(self.bands)[nameind])
        if names is None:
            names = self.bands
        outnames = ['AGE','METAL','MINI','INT_IMF','MASS','LOGTE','LOGL','LOGG','LABEL']+names
        
        
        # Get the closest isochrone on the grid
        if closest:
            nei = self.neighbors(age,metal)
            neiages = []
            neimetals = []
            for a,m in nei:
                neiages.append(a)
                neimetals.append(m)
            neiages = np.array(neiages)
            neimetals = np.array(neimetals)
            dist = np.sqrt((np.log10(neiages)-np.log10(age))**2+(neimetals-metal)**2)
            bestind = np.argmin(dist)
            bestage = neiages[bestind]
            bestmetal = neimetals[bestind]
            if verbose:
                print('Closest grid point is age=%6.2e, metal=%6.3f' % (bestage,bestmetal))

            aind, = np.where(self.ages==bestage)
            mind, = np.where(self.metals==bestmetal)
            ind1 = self._ind2ind1[aind[0],mind[0]]
            index = self._index[ind1]
            iso = self._data[index]
            iso = iso[(iso['LABEL']>=minlabel) & (iso['LABEL']<=maxlabel)]

            # Initialize the output catalog
            niso = len(iso)
            out = Table()
            out['AGE'] = np.zeros(niso,float)
            for n in outnames:
                out[n] = iso[n]

            # Create Isochrone object
            outiso = Isochrone(out,extdict=self._extdict)
                
            # Add distance modulus and extinction
            if distmod is not None:
                outiso.distmod = distmod
            if ext is not None:
                outiso.ext = ext

            return outiso
        
        # Exact match exists
        #   basically within the rounding error
        #if (np.min(np.abs(self.ages-age)) < 1e5 and
        #    np.min(np.abs(self.metals-metal)) < 1e-3):
        #    aind = np.argmin(np.abs(self.ages-age))
        #    mind = np.argmin(np.abs(self.metals-metal))
        #    ind1 = self._ind2ind1[aind,mind]
        if fast and minlabel>=self.fast.minlabel and maxlabel<=self.fast.maxlabel:
            # precomputed numpy interpolation (also used at grid nodes, so the
            # model is the same function everywhere)
            if verbose:
                print('Fast interpolation')
            tab = self.fast.table(np.log10(age),metal,names=names,minlabel=minlabel,maxlabel=maxlabel)
            outiso = Isochrone(tab,extdict=self._extdict)
        elif age in self.ages and metal in self.metals:
            aind, = np.where(self.ages==age)
            mind, = np.where(self.metals==metal)
            ind1 = self._ind2ind1[aind[0],mind[0]]
            index = self._index[ind1]
            iso = self._data[index]
            iso = iso[(iso['LABEL']>=minlabel) & (iso['LABEL']<=maxlabel)]

            if verbose:
                print('Exact match for age=%6.2e, metal=%6.3f' % (age,metal))

            # Initialize the output catalog
            niso = len(iso)
            out = Table()
            out['AGE'] = np.zeros(niso,float)
            for n in outnames:
                out[n] = iso[n]

            # Create Isochrone object
            outiso = Isochrone(out,extdict=self._extdict) 
        
        # Need to interpolate
        else:
            if verbose:
                print('Interpolating')
            outiso = self.interp(age,metal,names=names,minlabel=minlabel,maxlabel=maxlabel,verbose=verbose)
            outiso._extdict = self._extdict
            
        # Add distance modulus and extinction
        if distmod is not None:
            outiso.distmod = distmod
        if ext is not None:
            outiso.ext = ext
                
        return outiso

    @property
    def bands(self):
        """ Return the list of bands."""
        return self._bands
    
    @property
    def colnames(self):
        """ Return the isochrone data column names."""
        return self._data.colnames    
            
    @property
    def ages(self):
        """ Return unique ages."""
        return self._ages

    @property
    def agerange(self):
        """ Return the range of unique ages."""
        return self._agerange

    @property
    def minage(self):
        """ Return the minimum age."""
        return self._agerange[0]

    @property
    def maxage(self):
        """ Return the maximum age."""
        return self._agerange[1]
    
    @property
    def metals(self):
        """ Return unique metals."""
        return self._metals

    @property
    def metalrange(self):
        """ Return the range of unique metallicity."""
        return self._metalrange

    @property
    def minmetal(self):
        """ Return the minimum metallicity."""
        return self._metalrange[0]

    @property
    def maxmetal(self):
        """ Return the maximum metallicity."""
        return self._metalrange[1]

    def neighbors(self,age,metal):
        """ Get the closest neighbors below and above this point in the grid
            needed for interpolation."""

        # Get closest neighbors
        # Ages
        #  check for exact match
        if age in self.ages:
            loaind, = np.where(self.ages==age)
            hiaind = None
            loage = self.ages[loaind[0]]
        else:
            loaind, = np.where(self.ages <= age)
            hiaind, = np.where(self.ages > age)
            nhiaind = len(hiaind)
            if nhiaind>0:
                loaind = np.max(loaind)
                hiaind = np.min(hiaind)
            if nhiaind==0:  # at upper edge
                loaind, = np.where(self.ages < age)
                loaind = np.max(loaind)
                hiaind, = np.where(self.ages >= age)
                hiaind = np.max(hiaind)
            loage = self.ages[loaind]
            hiage = self.ages[hiaind]
        # Metals
        #  check for exact match
        if metal in self.metals:
            lomind, = np.where(self.metals==metal)
            himind = None
            lometal = self.metals[lomind[0]]
        else:
            lomind, = np.where(self.metals <= metal)
            himind, = np.where(self.metals > metal)
            nhimind = len(himind)
            if nhimind>0:
                lomind = np.max(lomind)
                himind = np.min(himind)
            if nhimind==0:  # at upper edge
                lomind, = np.where(self.metals < metal)
                lomind = np.max(lomind)
                himind, = np.where(self.metals >= metal)
                himind = np.max(himind)
            lometal = self.metals[lomind]
            himetal = self.metals[himind]   

        if hiaind is None and himind is None:
            return ([loage,lometal])
        if hiaind is None:
            return ([loage,lometal],[loage,himetal])
        if himind is None:
            return ([loage,lometal],[hiage,lometal])
        return ([loage,lometal],[loage,himetal],[hiage,lometal],[hiage,himetal])
        
    def interp(self,age,metal,names=None,minlabel=1,maxlabel=7,verbose=False):
        """ Interpolate in grid for this age and metallicity."""
        return isointerp(self,age,metal,names=names,minlabel=minlabel,maxlabel=maxlabel,verbose=verbose)
    
    def copy(self):
        """ Return a copy of self."""
        return copy.deepcopy(self)

    @classmethod
    def read(cls,files):
        """ Read from files """
        return load(files)
    
    #def write(self):
    #  write to file and keep index as well


class FastInterp:
    """
    Fast isochrone interpolation with precomputed numpy arrays.

    Each grid isochrone is split by evolutionary label, and each label's
    segment is resampled once onto a fixed set of points in normalized initial
    mass, x = (MINI-min)/(max-min) within the label (the same independent
    variable isointerp2 uses).  The x points per label are quantiles of the
    pooled x values of all grid isochrones, so the sampling follows where the
    original points are dense.  After that, an isochrone at any (age, metal)
    is a bilinear average of four arrays in (log age, metal), with the label
    present only if all contributing nodes have it.

    The result differs from isointerp() only by linear (instead of quadratic)
    resampling within each label, well below photometric errors.

    Parameters
    ----------
    grid : IsoGrid
       The isochrone grid to precompute.
    minlabel, maxlabel : int, optional
       Evolutionary labels to keep.  Default 1-7 (MS through early AGB).
    oversample : int, optional
       Number of resampled points per label, as a multiple of the largest
       number of original points in that label.  Default 2.

    Attributes
    ----------
    logages, metals : numpy.ndarray
       Grid nodes in log10(age/yr) and [M/H].
    columns : list of str
       Columns stored: COLUMNS plus the grid's photometric bands.
    labels : list of int
       Labels present in the grid.
    cube : numpy.ndarray of float32, shape (nage, nmetal, npoints, ncolumns)
       Resampled values of every column at every node (~100 MB for PARSEC).
    has : numpy.ndarray of bool, shape (nage, nmetal, nlabels)
       Whether each node has each label.

    Examples
    --------
    >>> fi = FastInterp(grid)
    >>> cols, lab = fi(10.05, -1.2, names=['GAIAEDR3_GMAG', 'GAIAEDR3_GRPMAG'])
    """

    COLUMNS = ['MINI','INT_IMF','MASS','LOGTE','LOGL','LOGG']

    def __init__(self,grid,minlabel=1,maxlabel=7,oversample=2):
        self.minlabel = minlabel
        self.maxlabel = maxlabel
        self.logages = np.log10(grid.ages)
        self.metals = np.asarray(grid.metals,float)
        self.columns = self.COLUMNS+list(grid.bands)
        self.colindex = {c:i for i,c in enumerate(self.columns)}
        nage,nmet = len(self.logages),len(self.metals)
        data = grid._data
        allcols = np.vstack([np.asarray(data[c],float) for c in self.columns]).T
        label = np.asarray(data['LABEL']).astype(int)
        mini = np.asarray(data['MINI'],float)
        labels = np.arange(minlabel,maxlabel+1)

        # pooled x values per label -> sample points
        xs = {l:[] for l in labels}
        nmax = {l:0 for l in labels}
        segs = {}
        for i in range(nage):
            for j in range(nmet):
                ind = grid._index[grid._ind2ind1[i,j]]
                for l in labels:
                    sel = ind[label[ind]==l]
                    if len(sel)==0:
                        continue
                    sel = sel[np.argsort(mini[sel],kind='stable')]
                    m = mini[sel]
                    x = (m-m[0])/(m[-1]-m[0]) if len(sel)>1 and m[-1]>m[0] else np.zeros(len(sel))
                    segs[(i,j,l)] = (x,allcols[sel])
                    xs[l].append(x)
                    nmax[l] = max(nmax[l],len(sel))
        self.xgrid = {}
        for l in labels:
            if nmax[l]==0:
                continue
            npts = max(2,oversample*nmax[l])
            pooled = np.unique(np.concatenate(xs[l]))
            q = np.quantile(pooled,np.linspace(0,1,npts))
            q[0],q[-1] = 0.0,1.0
            self.xgrid[l] = np.unique(q)
        self.labels = [l for l in labels if l in self.xgrid]
        self.offsets = {}
        n = 0
        for l in self.labels:
            self.offsets[l] = (n,n+len(self.xgrid[l]))
            n += len(self.xgrid[l])
        self.npoints = n
        # resampled cube (nage,nmet,npoints,ncol) and label presence
        ncol = len(self.columns)
        self.cube = np.zeros((nage,nmet,n,ncol),np.float32)
        self.has = np.zeros((nage,nmet,len(self.labels)),bool)
        for (i,j,l),(x,vals) in segs.items():
            if l not in self.offsets:
                continue
            a,b = self.offsets[l]
            xg = self.xgrid[l]
            if len(x)==1 or np.all(x==x[0]):
                self.cube[i,j,a:b,:] = vals.mean(axis=0)
            else:
                # x can repeat at ties in MINI; np.interp needs increasing x
                xu,first = np.unique(x,return_index=True)
                for c in range(ncol):
                    self.cube[i,j,a:b,c] = np.interp(xg,xu,vals[first,c])
            self.has[i,j,self.labels.index(l)] = True
        self.pointlabel = np.concatenate([np.full(len(self.xgrid[l]),l) for l in self.labels])

    def weights(self,logage,metal):
        """
        Bilinear interpolation weights in (log age, metal).

        Parameters
        ----------
        logage : float
           log10 of the age in years.
        metal : float
           Metallicity [M/H] (dex).

        Returns
        -------
        wts : list of tuple
           (i, j, w): age index, metallicity index and weight, for the up to
           four surrounding nodes with w > 1e-12.  The weights sum to one.

        Raises
        ------
        ValueError
           If (logage, metal) is outside the grid.
        """
        la,mt = self.logages,self.metals
        if not (la[0]<=logage<=la[-1]) or not (mt[0]<=metal<=mt[-1]):
            raise ValueError('logage=%.3f metal=%.3f is outside the grid' % (logage,metal))
        i = int(np.clip(np.searchsorted(la,logage)-1,0,len(la)-2))
        j = int(np.clip(np.searchsorted(mt,metal)-1,0,len(mt)-2))
        fa = (logage-la[i])/(la[i+1]-la[i])
        fm = (metal-mt[j])/(mt[j+1]-mt[j])
        out = []
        for di,wa in ((0,1-fa),(1,fa)):
            for dj,wm in ((0,1-fm),(1,fm)):
                w = wa*wm
                if w>1e-12:
                    out.append((i+di,j+dj,w))
        return out

    def __call__(self,logage,metal,names=None,minlabel=None,maxlabel=None):
        """
        Interpolated isochrone as plain arrays.

        Parameters
        ----------
        logage : float
           log10 of the age in years.
        metal : float
           Metallicity [M/H] (dex).
        names : list of str, optional
           Photometric columns to return.  Default: all bands.
        minlabel, maxlabel : int, optional
           Restrict the labels returned.

        Returns
        -------
        cols : dict of numpy.ndarray
           COLUMNS (MINI, INT_IMF, MASS, LOGTE, LOGL, LOGG) and the requested
           bands (absolute magnitudes).
        label : numpy.ndarray of int
           Evolutionary label of each point.  Only labels present in every
           contributing node (and inside minlabel-maxlabel) are returned.

        Raises
        ------
        ValueError
           If (logage, metal) is outside the grid.
        """
        wts = self.weights(logage,metal)
        keep = np.ones(len(self.labels),bool)
        for i,j,w in wts:
            keep &= self.has[i,j]
        if minlabel is not None:
            keep &= np.array(self.labels)>=minlabel
        if maxlabel is not None:
            keep &= np.array(self.labels)<=maxlabel
        cols = self.COLUMNS+(list(names) if names is not None else self.columns[len(self.COLUMNS):])
        ci = [self.colindex[c] for c in cols]
        rows = np.concatenate([np.arange(*self.offsets[l]) for l,k in zip(self.labels,keep) if k]) \
               if np.any(keep) else np.zeros(0,int)
        vals = 0.0
        for i,j,w in wts:
            vals = vals + w*self.cube[i,j][np.ix_(rows,ci)].astype(float)
        out = {c:vals[:,k] for k,c in enumerate(cols)}
        return out,self.pointlabel[rows]

    def table(self,logage,metal,names=None,minlabel=None,maxlabel=None):
        """
        Interpolated isochrone as an astropy Table in the IsoGrid layout.

        Parameters
        ----------
        logage : float
           log10 of the age in years.
        metal : float
           Metallicity [M/H] (dex).
        names : list of str, optional
           Photometric columns to include.  Default: all bands.
        minlabel, maxlabel : int, optional
           Restrict the labels returned.

        Returns
        -------
        tab : astropy.table.Table
           Columns AGE (years), METAL, MINI, INT_IMF, MASS, LOGTE, LOGL,
           LOGG, LABEL and the bands.
        """
        cols,lab = self(logage,metal,names=names,minlabel=minlabel,maxlabel=maxlabel)
        tab = Table()
        tab['AGE'] = np.full(len(lab),10**logage)
        tab['METAL'] = np.full(len(lab),float(metal))
        for c in self.COLUMNS:
            tab[c] = cols[c]
        tab['LABEL'] = lab
        for c in cols:
            if c not in self.COLUMNS:
                tab[c] = cols[c]
        return tab
