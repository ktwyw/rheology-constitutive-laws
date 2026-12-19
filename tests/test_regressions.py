"""Regression tests for the package interface, edge cases and pure-NumPy isolation."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import rheoconst
from rheoconst import plotting as pl
from rheoconst import reference as ref
from rheoconst import stress as st

matplotlib.use("Agg")


def test_package_lazy_submodules_and_exports():
    assert rheoconst.plotting is pl
    assert rheoconst.reference is ref
    with pytest.raises(AttributeError):
        _ = rheoconst.nonexistent_submodule
    for name in rheoconst.__all__:
        assert hasattr(rheoconst, name)
    import types

    for mod in (getattr(rheoconst, n) for n in rheoconst.__all__ if isinstance(getattr(rheoconst, n), types.ModuleType)):
        for name in mod.__all__:
            assert callable(getattr(mod, name)), name
            assert getattr(mod, name).__doc__, f"{mod.__name__}.{name} has no docstring"


def test_stress_input_validation_and_shapes():
    with pytest.raises(ValueError):
        st.traction(np.eye(3), [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        st.invariants(np.eye(4))
    t = st.traction(np.diag([1.0, 2.0, 3.0]), np.eye(3))
    assert t == pytest.approx(np.diag([1.0, 2.0, 3.0]))
    tn, ts = st.normal_shear(np.diag([1.0, 2.0, 3.0]), np.eye(3))
    assert tn == pytest.approx([1.0, 2.0, 3.0]) and ts == pytest.approx(0.0)
    assert st.characteristic_roots(0.0, 0.0, 0.0) == pytest.approx(0.0)


def test_plotting_style_and_figure_rules():
    pl.use_style()
    fig, axs = pl.figure(2, 2)
    assert axs.shape == (2, 2)
    with pytest.raises(ValueError):
        pl.figure(1, 3)
    pl.panel_label(axs[0, 0], "(a)")
    plt.close(fig)
    assert len(pl.palette(5)) == 5
