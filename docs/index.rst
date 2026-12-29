*******
Chronos
*******

.. image:: _static/logo/chronos_clockmark.png
   :alt: Chronos logo
   :width: 420

Introduction
============
|Chronos| [#f1]_ fits isochrones to the photometry of star clusters.  It
returns the age, metallicity, extinction and distance modulus of a cluster,
with uncertainties, from a catalog of the cluster region (members and field
stars) in any number of bands.

Since version 2 the default fitting method compares every star with an
IMF-weighted, densely sampled isochrone directly in *N*-band magnitude space,
rather than in one color--magnitude diagram.  All bands are fitted together,
each with its own uncertainties; field stars, the catalog's magnitude limits,
unresolved binaries and differential reddening are part of the model.

.. toctree::
   :maxdepth: 1

   install
   gettingstarted
   method
   examples
   cli
   validation
   modules


Index
=====

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

.. rubric:: Footnotes

.. [#f1] `Chronos <https://en.wikipedia.org/wiki/Chronos>`_ is the personification of time in pre-Socratic philosophy and later literature.
