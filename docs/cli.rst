**********************
Command-line interface
**********************

The script ``chronos`` fits one or more catalog FITS files:

.. code-block:: bash

    chronos NGC104_gaiaedr3_pmcut.fits \
        --catnames GAIAEDR3_GMAG,GAIAEDR3_GBPMAG,GAIAEDR3_GRPMAG \
        --caterrnames GAIAEDR3_GMAG_ERR,GAIAEDR3_GBPMAG_ERR,GAIAEDR3_GRPMAG_ERR \
        -p -v

Arguments::

  usage: chronos [-h] [--catnames CATNAMES] [--isonames ISONAMES]
                 [--outfile OUTFILE] [--initpar INITPAR]
                 [--caterrnames CATERRNAMES] [--fixed FIXED] [-m] [--reject]
                 [--nsigrej NSIGREJ] [--extdict EXTDICT] [--figfile FIGFILE]
                 [-d OUTDIR] [-l] [-p] [-c] [-v] [-t]
                 files [files ...]

  positional arguments:
    files                 Photometry catalog FITS files or list

  optional arguments:
    --catnames            List of photometry column names
    --isonames            List of isochrone photometry column names
    --outfile             Output filename
    --initpar             Initial estimates for [age,metal,ext,distmod]
    --caterrnames         List of photometric uncertainty column names
    --fixed               Parameters to hold fixed (e.g. AGE:5e9,METAL:-0.75)
    -m, --mcmc            Run MCMC
    --reject              Reject outliers (nearest method only)
    --nsigrej             Outlier rejection Nsigma
    --extdict             Extinction coefficients (e.g. [SDSS_UMAG:1.57465,SDSS_GMAG:1.22651])
    --figfile             Figure filename
    -d, --outdir          Output directory
    -l, --list            Input is a list of FITS files
    -p, --plot            Save the plots
    -c, --corner          Make corner plot with MCMC results
    -v, --verbose         Verbose output
    -t, --timestamp       Add timestamp to Verbose output

The script uses the default method (``mag``).  For binaries, differential
reddening or magnitude limits, call :func:`chronos.fit` from Python.
