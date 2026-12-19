"""Chapter 1: the stress tensor."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import reference as ref
from rheoconst import stress as st

T_EX = np.array([[1.0, 0.0, 0.0], [0.0, 3.0, -1.0], [0.0, -1.0, 3.0]])


def test_worked_example_traction_and_invariants():
    n = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    assert st.traction(T_EX, n) == pytest.approx(np.array([1.0, 3.0, -1.0]) / np.sqrt(2.0))
    tnn, tns = st.normal_shear(T_EX, n)
    assert tnn == pytest.approx(2.0) and tns == pytest.approx(np.sqrt(1.5))
    assert st.invariants(T_EX) == pytest.approx((7.0, 14.0, 8.0))
    assert st.principal_stresses(T_EX) == pytest.approx([1.0, 2.0, 4.0])
    assert st.mohr_extremes([1.0, 2.0, 4.0])["max_shear"] == 1.5


def test_rod_plane_stress_matches_general_formula():
    th = np.radians(np.linspace(0.0, 89.0, 12))
    sn, ss = st.rod_plane_stress(40.0, th)
    n = np.c_[np.cos(th), np.sin(th), np.zeros_like(th)]
    tn, ts = st.normal_shear(np.diag([40.0, 0.0, 0.0]), n)
    assert tn == pytest.approx(sn, abs=1e-12) and ts == pytest.approx(ss, abs=1e-12)
    assert st.rod_plane_stress(40.0, np.pi / 4)[1] == pytest.approx(20.0)


def test_cauchy_formula_by_tetrahedron_balance():
    rng = np.random.default_rng(1)
    for _ in range(50):
        T = rng.normal(size=(3, 3))
        n = np.abs(rng.normal(size=3)) + 0.05
        assert np.abs(ref.tetrahedron_balance(T, n, size=rng.uniform(0.2, 2.0))).max() < 1e-12
    with pytest.raises(ValueError):
        ref.tetrahedron_balance(T_EX, [1.0, -1.0, 1.0])


def test_symmetry_and_cube_torque():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(3, 3))
    assert ref.cube_torque(A, edge=0.5) == pytest.approx(0.5**3 * st.axial_vector(A), abs=1e-13)
    assert np.abs(ref.cube_torque(st.symmetric_part(A))).max() < 1e-13
    assert np.abs(st.axial_vector(st.symmetric_part(A))).max() == 0.0
    assert st.symmetric_part(A) + st.antisymmetric_part(A) == pytest.approx(A)


def test_pressure_drops_out_of_normal_stress_differences():
    tau = np.array([[500.0, 120.0, 0.0], [120.0, 300.0, 0.0], [0.0, 0.0, 250.0]])
    for p in (0.0, 1.0e3, 1.0e6):
        T = -p * np.eye(3) + tau
        assert st.normal_stress_differences(T) == pytest.approx((200.0, 50.0))
        assert st.split_pressure(T, p) == pytest.approx(tau)


def test_closed_form_jacobi_and_lapack_agree():
    rng = np.random.default_rng(3)
    for _ in range(200):
        S = ref.random_symmetric(rng)
        lam, vec = ref.eigh_lapack(S)
        assert st.principal_stresses(S) == pytest.approx(lam, abs=1e-12)
        jv, jV, hist = st.jacobi_eigh(S)
        assert jv == pytest.approx(lam, abs=1e-12)
        assert np.abs(S @ jV - jV * jv).max() < 1e-12
        assert jV.T @ jV == pytest.approx(np.eye(3), abs=1e-13)
        assert hist[-1] < 1e-13 * np.linalg.norm(S) and np.all(np.diff(hist) < 0)


def test_invariants_are_frame_independent_and_rotate_checks():
    rng = np.random.default_rng(4)
    I0 = np.array(st.invariants(T_EX))
    for Q in ref.random_rotation(rng, 50):
        assert np.array(st.invariants(st.rotate(T_EX, Q))) == pytest.approx(I0, rel=1e-12)
    assert st.plane_rotation(T_EX, 0, np.pi / 4)[1, 2] == pytest.approx(0.0, abs=1e-15)  # principal axes of the example
    with pytest.raises(ValueError):
        st.rotate(T_EX, 2.0 * np.eye(3))


def test_degenerate_roots_and_shear_principal_axes():
    for d in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
        rng = np.random.default_rng(5)
        for _ in range(100):
            Q = ref.random_rotation(rng)
            T = Q @ np.diag(40.0 * np.array(d, float)) @ Q.T
            assert np.all(np.isfinite(st.principal_stresses(T)))
            assert st.jacobi_eigh(T)[0] == pytest.approx(np.sort(40.0 * np.array(d, float)), abs=1e-11)
    chi, dsig = st.principal_axes_shear(1000.0, 2000.0)
    assert np.degrees(chi) == pytest.approx(22.5) and dsig == pytest.approx(np.hypot(2000.0, 2000.0))
    tau = np.array([[2000.0, 1000.0, 0.0], [1000.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    v, V, _ = st.jacobi_eigh(tau)
    assert v[2] - v[0] == pytest.approx(dsig)
    with pytest.raises(ValueError):
        st.traction(np.eye(2), [1.0, 0.0, 0.0])
