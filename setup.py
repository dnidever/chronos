#!/usr/bin/env python
"""Build script for Chronos.

All package metadata (name, version, dependencies, package data) lives in
``setup.cfg``.  This file only calls :func:`setuptools.setup` so that
legacy ``python setup.py ...`` commands still work.

The package is published on PyPI as ``thechronos`` (the name ``chronos`` is
taken by an unrelated project); it is imported as ``chronos``.
"""

from setuptools import setup

setup()
