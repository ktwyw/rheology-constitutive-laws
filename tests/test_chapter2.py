"""Chapter 2: finite deformation."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import deformation as df
from rheoconst import reference as ref


def _random_gradient(rng):
    while True:
        F = np.eye(3) + 0.6 * rng.normal(size=(3, 3))
        if np.linalg.det(F) > 0.2:
            return F


def test_standard_deformations_preserve_volume_and_give_known_tensors():
    for F in (df.uniaxial(2.0), df.equibiaxial(2.0), df.planar(2.0), df.simple_shear(1.7), df.rotation(0.6)):
        assert np.linalg.det(F) == pytest.approx(1.0)
    B = df.finger(df.simple_shear(1.0))
    assert B == pytest.approx(np.array([[2.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    assert df.cauchy_green(df.simple_shear(1.0))[1, 1] == pytest.approx(2.0)
    assert df.finger(df.rotation(0.6, axis=0)) == pytest.approx(np.eye(3))
    with pytest.raises(ValueError):
        df.uniaxial(0.0)


def test_invariants_of_standard_deformations():
    lam, g = 1.8, 2.5
    assert df.invariants(df.finger(df.uniaxial(lam))) == pytest.approx((lam**2 + 2 / lam, 2 * lam + lam**-2, 1.0))
    assert df.invariants(df.finger(df.equibiaxial(lam))) == pytest.approx((2 * lam**2 + lam**-4, lam**4 + 2 / lam**2, 1.0))
    i1, i2, i3 = df.invariants(df.finger(df.simple_shear(g)))
    assert (i1, i2, i3) == pytest.approx((3 + g * g, 3 + g * g, 1.0))
    p1, p2, _ = df.invariants(df.finger(df.planar(lam)))
    assert p1 == pytest.approx(p2) and p1 == pytest.approx(lam**2 + lam**-2 + 1)


def test_polar_decomposition_against_svd():
    rng = np.random.default_rng(0)
    for _ in range(100):
        F = _random_gradient(rng)
        R, U, V, hist = df.polar_decomposition(F)
        Rs, Us, Vs = ref.polar_scipy(F)
        assert R == pytest.approx(Rs, abs=1e-12) and U == pytest.approx(Us, abs=1e-12) and V == pytest.approx(Vs, abs=1e-12)
        assert R @ U == pytest.approx(F, abs=1e-13) and V @ R == pytest.approx(F, abs=1e-13)
        assert len(hist) <= 12
    with pytest.raises(ValueError):
        df.polar_decomposition(np.diag([1.0, 1.0, -1.0]))


def test_simple_shear_principal_stretches_and_rotation():
    for g in (0.1, 1.0, 10.0):
        lp, lm, chi = df.shear_principal_stretches(g)
        lams, vecs = df.principal_stretches(df.simple_shear(g))
        assert lams[[2, 0]] == pytest.approx([lp, lm]) and lams[1] == pytest.approx(1.0)
        assert lp * lm == pytest.approx(1.0) and np.tan(2 * chi) == pytest.approx(2 / g)
        v = vecs[:, 2] * np.sign(vecs[0, 2])
        assert np.arctan2(v[1], v[0]) == pytest.approx(chi)
        R = df.polar_decomposition(df.simple_shear(g))[0]
        assert np.arctan2(R[1, 0], R[0, 0]) == pytest.approx(-np.arctan(g / 2))
    assert df.shear_principal_stretches(1.0)[0] == pytest.approx((1 + np.sqrt(5)) / 2)


def test_stretch_area_and_sphere_averages():
    rng = np.random.default_rng(1)
    F = df.simple_shear(1.0)
    assert df.stretch(F, [0, 1, 0]) == pytest.approx(np.sqrt(2.0))
    assert df.area_ratio(F, [0, 1, 0]) == pytest.approx(1.0) and df.area_ratio(F, [1, 0, 0]) == pytest.approx(np.sqrt(2.0))
    for _ in range(20):
        F = _random_gradient(rng)
        F = df.isochoric_split(F)[1]
        i1, i2, _ = df.invariants(df.finger(F))
        assert ref.sphere_average(lambda n, F=F: df.stretch(F, n) ** 2) == pytest.approx(i1 / 3, rel=1e-12)
        assert ref.sphere_average(lambda n, F=F: df.area_ratio(F, n) ** 2) == pytest.approx(i2 / 3, rel=1e-12)
    n = ref.random_directions(rng, 1000)
    assert np.linalg.norm(n, axis=1) == pytest.approx(1.0)


def test_frame_indifference_and_shared_invariants():
    rng = np.random.default_rng(2)
    for _ in range(50):
        F, Q = _random_gradient(rng), ref.random_rotation(rng)
        assert df.cauchy_green(Q @ F) == pytest.approx(df.cauchy_green(F), abs=1e-12)
        assert df.finger(Q @ F) == pytest.approx(Q @ df.finger(F) @ Q.T, abs=1e-12)
        assert df.invariants(df.finger(F)) == pytest.approx(df.invariants(df.cauchy_green(F)), rel=1e-10)
        assert df.invariants(df.finger(F))[2] == pytest.approx(np.linalg.det(F) ** 2)


def test_torsion_gradient_against_finite_differences():
    rng = np.random.default_rng(3)
    for X in rng.uniform(-0.5, 0.5, size=(20, 3)):
        Fa = df.torsion_gradient(X, 1.5, 1.2)
        assert ref.gradient_fd(ref.torsion_map(1.5, 1.2), X, 1e-5) == pytest.approx(Fa, abs=1e-8)
        assert np.linalg.det(Fa) == pytest.approx(1.0)
        assert df.invariants(df.finger(df.torsion_gradient(X, 1.5)))[0] - 3 == pytest.approx(1.5**2 * (X[0] ** 2 + X[1] ** 2))


def test_strain_measures_and_isochoric_split():
    g = 1e-3
    F = df.simple_shear(g)
    assert np.abs(df.finger(F) - np.eye(3) - 2 * df.small_strain(F)).max() == pytest.approx(g * g)
    assert df.small_strain(F)[0, 1] == pytest.approx(g / 2)
    assert df.hencky_strain(df.uniaxial(3.0))[0, 0] == pytest.approx(np.log(3.0))
    assert np.trace(df.hencky_strain(df.simple_shear(2.0))) == pytest.approx(0.0, abs=1e-13)
    J, Fbar = df.isochoric_split(df.simple_shear(0.3) @ np.diag([0.8, 1.05, 1.05]))
    assert J == pytest.approx(0.882) and np.linalg.det(Fbar) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        df.finger(np.eye(2))
