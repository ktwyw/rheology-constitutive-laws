"""Rheology Constitutive Laws by Computing: a small NumPy package under an open book of executed notebooks.

The core needs NumPy only.  SciPy is used in :mod:`rheoconst.reference` (independent checks) and Matplotlib only in
:mod:`rheoconst.plotting`.
"""

from __future__ import annotations

import importlib

from . import (
    convected,
    deformation,
    differential,
    elastic,
    equilibrium,
    gnf,
    kbkz,
    kinematics,
    lodge,
    lve,
    matfunc,
    phenomena,
    plastic,
    spectra,
    stress,
    thermal,
)

__version__ = "1.0.0"

_LAZY_SUBMODULES = frozenset({"plotting", "reference"})


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "convected",
    "deformation",
    "differential",
    "elastic",
    "equilibrium",
    "gnf",
    "kbkz",
    "kinematics",
    "lodge",
    "lve",
    "matfunc",
    "phenomena",
    "plastic",
    "spectra",
    "stress",
    "thermal",
]
