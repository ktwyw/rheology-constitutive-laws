"""Chapter 5: velocity gradient and the Newtonian liquid."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import deformation as df
from rheoconst import kinematics as kn
from rheoconst import reference as ref


def _random_flow(rng):
    L = rng.normal(size=(3, 3))
    return L - np.trace(L) / 3 * np.eye(3)


def test_standard_flows_and_their_split():
    for L in (kn.uniaxial(1.3), kn.equibiaxial(0.7), kn.planar(2.0), kn.shear(1.0), kn.rotation(3.0), kn.mixed(1.0, 0.4)):
        assert np.trace(L) == pytest.approx(0.0)
        assert kn.rate_of_deformation(L) + kn.vorticity(L) == pytest.approx(L)
    assert np.abs(kn.vorticity(kn.uniaxial(1.0))).max() == 0.0
    assert np.abs(kn.rate_of_deformation(kn.rotation(1.0))).max() == 0.0
    assert 2 * kn.rate_of_deformation(kn.shear(2.0))[0, 1] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        kn.rate_of_deformation(np.eye(2))


def test_matrix_exponential_against_scipy_and_ode():
    rng = np.random.default_rng(0)
    for _ in range(20):
        L = _random_flow(rng)
        ref_exp = ref.expm_scipy(1.5 * L)
        assert kn.deformation_gradient(L, 1.5) == pytest.approx(ref_exp, rel=1e-10, abs=1e-10)
        assert np.linalg.det(kn.deformation_gradient(L, 1.5)) == pytest.approx(1.0)
    assert ref.deformation_ode(L, 1.5) == pytest.approx(ref_exp, rel=1e-8, abs=1e-8)
    assert kn.deformation_gradient(kn.shear(2.0), 1.5) == pytest.approx(df.simple_shear(3.0))
    assert kn.deformation_gradient(kn.uniaxial(1.0), np.log(2.0)) == pytest.approx(df.uniaxial(2.0))
    assert kn.deformation_gradient(kn.rotation(1.0), 0.4) == pytest.approx(df.rotation(0.4))


def test_invariants_shear_rate_and_bound():
    assert kn.invariants_2d(kn.uniaxial(1.0)) == pytest.approx((0.0, -3.0, 2.0))
    assert kn.invariants_2d(kn.shear(2.0)) == pytest.approx((0.0, -4.0, 0.0))
    assert kn.invariants_2d(kn.equibiaxial(1.0)) == pytest.approx((0.0, -12.0, -16.0))
    assert kn.shear_rate(kn.shear(2.5)) == pytest.approx(2.5) and kn.shear_rate(kn.uniaxial(1.0)) == pytest.approx(np.sqrt(3))
    rng = np.random.default_rng(1)
    for _ in range(200):
        _, i2, i3 = kn.invariants_2d(_random_flow(rng))
        assert abs(i3) <= 2 * (-i2 / 3) ** 1.5 * (1 + 1e-12)


def test_stretch_rate_and_rate_of_finger_tensor():
    rng = np.random.default_rng(2)
    L = _random_flow(rng)
    dx = rng.normal(size=3)
    h = 1e-6
    f = lambda t: np.sum((kn.deformation_gradient(L, t) @ dx) ** 2)
    assert (f(h) - f(-h)) / (2 * h) == pytest.approx(dx @ (2 * kn.rate_of_deformation(L)) @ dx, rel=1e-7)
    assert kn.stretch_rate(L, dx) == pytest.approx(dx @ kn.rate_of_deformation(L) @ dx / (dx @ dx))
    Bdot = (df.finger(kn.deformation_gradient(L, h)) - df.finger(kn.deformation_gradient(L, -h))) / (2 * h)
    assert Bdot == pytest.approx(2 * kn.rate_of_deformation(L), abs=1e-7)
    assert kn.stretch_rate(kn.shear(1.0), [[1, 1, 0], [1, -1, 0], [1, 0, 0]]) == pytest.approx([0.5, -0.5, 0.0])


def test_newtonian_stress_extensional_viscosities_and_objectivity():
    eta = 3.0
    T = kn.newtonian_stress(kn.shear(2.0), eta, p=1.0)
    assert T[0, 1] == pytest.approx(6.0) and T[0, 0] - T[1, 1] == pytest.approx(0.0) and T[1, 1] == pytest.approx(-1.0)
    assert kn.newtonian_stress(kn.uniaxial(1.0), eta)[0, 0] - kn.newtonian_stress(kn.uniaxial(1.0), eta)[1, 1] == pytest.approx(3 * eta)
    Tb = kn.newtonian_stress(kn.equibiaxial(1.0), eta)
    Tp = kn.newtonian_stress(kn.planar(1.0), eta)
    assert Tb[0, 0] - Tb[2, 2] == pytest.approx(6 * eta) and Tp[0, 0] - Tp[1, 1] == pytest.approx(4 * eta)
    rng = np.random.default_rng(3)
    L, Q = _random_flow(rng), ref.random_rotation(rng)
    assert kn.newtonian_stress(L + kn.rotation(5.0), eta) == pytest.approx(kn.newtonian_stress(L, eta))
    assert kn.newtonian_stress(Q @ L @ Q.T, eta) == pytest.approx(Q @ kn.newtonian_stress(L, eta) @ Q.T)
    assert np.abs(kn.newtonian_stress(kn.rotation(4.0), eta)).max() == 0.0


def test_dissipation_equals_surface_power():
    rng = np.random.default_rng(4)
    for _ in range(10):
        L = _random_flow(rng)
        T = kn.newtonian_stress(L, 2.0, p=rng.normal())
        assert ref.surface_power(T, L, edge=1.3) == pytest.approx(1.3**3 * kn.dissipation(L, 2.0), rel=1e-12)
        assert kn.dissipation(L, 2.0) == pytest.approx(2.0 * kn.shear_rate(L) ** 2)
    assert kn.dissipation(kn.uniaxial(1.0), 1.0) == pytest.approx(3.0)


def test_flow_type_and_growth():
    assert kn.flow_type(kn.planar(1.0)) == pytest.approx(1.0) and kn.flow_type(kn.shear(1.0)) == pytest.approx(0.0)
    assert kn.flow_type(kn.rotation(1.0)) == pytest.approx(-1.0)
    for alpha in (0.25, 0.5, -0.5):
        assert kn.flow_type(kn.mixed(1.0, alpha)) == pytest.approx(alpha)
    s5 = df.principal_stretches(kn.deformation_gradient(kn.mixed(1.0, 0.25), 5.0))[0][2]
    s10 = df.principal_stretches(kn.deformation_gradient(kn.mixed(1.0, 0.25), 10.0))[0][2]
    assert np.log(s10 / s5) / 5 == pytest.approx(0.5, abs=1e-3)
    with pytest.raises(ValueError):
        kn.flow_type(np.zeros((3, 3)))
    assert kn.invariants_2d(kn.eccentric_disks(2.0, 0.1))[1] == pytest.approx(-0.04)


def test_thread_under_constant_force():
    a, ell = kn.thread_constant_force(np.array([0.0, 1.5]), 0.01, 1e-6, 1e4)
    assert a == pytest.approx([1e-6, 0.5e-6]) and ell == pytest.approx([1.0, 2.0])
    with pytest.raises(ValueError):
        kn.thread_constant_force(3.1, 0.01, 1e-6, 1e4)
    assert kn.expm(np.zeros((3, 3))) == pytest.approx(np.eye(3))
