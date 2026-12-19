"""Chapter 7: plastic behaviour (yield-stress liquids)."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import gnf
from rheoconst import kinematics as kn
from rheoconst import plastic as pl
from rheoconst import reference as ref

TY, EP, M, N, EC = 20.0, 0.5, 5.0, 0.5, 0.2
R = 0.010


def test_flow_curves_and_inverses():
    g = np.array([0.01, 1.0, 100.0])
    assert pl.bingham_rate(pl.bingham_stress(g, TY, EP), TY, EP) == pytest.approx(g)
    assert pl.herschel_bulkley_rate(pl.herschel_bulkley_stress(g, TY, M, N), TY, M, N) == pytest.approx(g)
    assert pl.casson_rate(pl.casson_stress(g, TY, EC), TY, EC) == pytest.approx(g)
    for f in (pl.bingham_rate(10.0, TY, EP), pl.herschel_bulkley_rate(10.0, TY, M, N), pl.casson_rate(10.0, TY, EC)):
        assert f == 0.0
    assert pl.herschel_bulkley_stress(g, TY, EP, 1.0) == pytest.approx(pl.bingham_stress(g, TY, EP))
    assert pl.casson_stress(100.0, TY, EC) == pytest.approx(80.0)


def test_regularised_models_approach_bingham():
    assert pl.papanastasiou_stress(1.0, TY, EP, 1.0, 100.0) == pytest.approx(20.5)
    assert pl.papanastasiou_stress(1e-8, TY, EP, 1.0, 100.0) / 1e-8 == pytest.approx(EP + 100.0 * TY, rel=1e-5)
    g = np.array([1e-4, 0.1, 10.0])
    b = pl.biviscous_stress(g, TY, EP, 500.0)
    assert b[0] == pytest.approx(0.05) and b[1:] == pytest.approx(pl.bingham_stress(g[1:], TY, EP))
    gc = TY / (500.0 - EP)
    assert pl.biviscous_stress(gc * (1 - 1e-9), TY, EP, 500.0) == pytest.approx(pl.biviscous_stress(gc * (1 + 1e-9), TY, EP, 500.0))


def test_three_dimensional_law_and_von_mises():
    rng = np.random.default_rng(0)
    L = rng.normal(size=(3, 3))
    L -= np.trace(L) / 3 * np.eye(3)
    T = pl.stress_tensor(L, lambda g: pl.bingham_stress(g, TY, EP))
    assert pl.von_mises(T) == pytest.approx(TY + EP * kn.shear_rate(L))
    Q = ref.random_rotation(rng)
    assert pl.von_mises(Q @ (T - 7.0 * np.eye(3)) @ Q.T) == pytest.approx(pl.von_mises(T))
    assert pl.stress_tensor(kn.shear(2.0), lambda g: pl.bingham_stress(g, TY, EP))[0, 1] == pytest.approx(21.0)
    assert np.all(pl.stress_tensor(np.zeros((3, 3)), lambda g: g) == 0.0)


def test_buckingham_reiner_against_quadrature_and_limits():
    for tw in (20.5, 40.0, 100.0, 1e4):
        q = pl.tube_flow_rate(tw, R, lambda t: pl.bingham_rate(t, TY, EP), TY)
        assert q == pytest.approx(float(pl.buckingham_reiner(tw, R, TY, EP)), rel=1e-9)
    assert pl.buckingham_reiner(15.0, R, TY, EP) == pytest.approx(0.0)
    assert pl.tube_flow_rate(15.0, R, lambda t: pl.bingham_rate(t, TY, EP), TY) == 0.0
    assert pl.buckingham_reiner(1e6, R, TY, EP) == pytest.approx(np.pi * R**3 * 1e6 / (4 * EP), rel=1e-4)
    eps = np.array([1e-5, 1e-4])
    q = pl.buckingham_reiner(TY * (1 + eps), R, TY, EP)
    assert np.log(q[1] / q[0]) / np.log(10.0) == pytest.approx(2.0, abs=1e-4)


def test_herschel_bulkley_tube_flow():
    for tw in (25.0, 60.0, 500.0):
        q = pl.tube_flow_rate(tw, R, lambda t: pl.herschel_bulkley_rate(t, TY, M, N), TY)
        assert q == pytest.approx(float(pl.tube_herschel_bulkley(tw, R, TY, M, N)), rel=1e-9)
    assert pl.tube_herschel_bulkley(60.0, R, TY, EP, 1.0) == pytest.approx(pl.buckingham_reiner(60.0, R, TY, EP))
    assert pl.tube_herschel_bulkley(60.0, R, 0.0, M, N) == pytest.approx(gnf.tube_power_law(60.0, R, M, N)[0])
    assert pl.tube_herschel_bulkley(10.0, R, TY, M, N) == 0.0


def test_plug_and_velocity_profile():
    tw = 60.0
    assert pl.plug_radius(tw, TY, R) == pytest.approx(R / 3) and pl.plug_radius(10.0, TY, R) == R
    r = np.array([0.0, 2e-3, 5e-3, 8e-3, R])
    v = pl.tube_velocity_bingham(r, tw, R, TY, EP)
    assert v[0] == v[1] and v[-1] == pytest.approx(0.0, abs=1e-15)
    vq = gnf.tube_velocity(r[2:4], tw, R, lambda t: pl.bingham_rate(t, TY, EP), order=200)
    assert vq == pytest.approx(v[2:4], rel=1e-9)
    rr = np.linspace(0, R, 20001)
    q = 2 * np.pi * np.sum(0.5 * (rr[1:] * pl.tube_velocity_bingham(rr[1:], tw, R, TY, EP) + rr[:-1] * pl.tube_velocity_bingham(rr[:-1], tw, R, TY, EP)) * np.diff(rr))
    assert q == pytest.approx(float(pl.buckingham_reiner(tw, R, TY, EP)), rel=1e-6)


def test_regularised_finite_volume_solution():
    tw = 60.0
    visc = lambda g: pl.papanastasiou_stress(g, TY, EP, 1.0, 100.0) / g
    _, v, Q = ref.tube_fv(2 * tw / R, R, visc, 100, iterations=4000, relax=0.5)
    assert Q == pytest.approx(float(pl.buckingham_reiner(tw, R, TY, EP)), rel=5e-4)
    assert v[0] == pytest.approx(float(pl.tube_velocity_bingham(0.0, tw, R, TY, EP)), rel=1e-3)


def test_flow_criteria_fits_and_extension_parameter():
    assert pl.bottle_wall_stress(1000.0, 9.81, 0.04, 0.015, 0.06) == pytest.approx(24.525)
    assert pl.sag_thickness(TY, 1000.0, 9.81) == pytest.approx(TY / 9810.0)
    assert pl.sag_thickness(TY, 1000.0, 9.81, np.radians(30)) == pytest.approx(2 * TY / 9810.0)
    g = np.linspace(1, 100, 25)
    assert pl.fit_bingham(g, pl.bingham_stress(g, TY, EP)) == pytest.approx((TY, EP))
    assert pl.fit_casson(g, pl.casson_stress(g, TY, EC)) == pytest.approx((TY, EC))
    assert pl.extension_parameter(kn.uniaxial(2.0)) == pytest.approx(1.0)
    assert pl.extension_parameter(kn.equibiaxial(2.0)) == pytest.approx(-1.0)
    assert pl.extension_parameter(kn.shear(1.0)) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        pl.extension_parameter(kn.rotation(1.0))
