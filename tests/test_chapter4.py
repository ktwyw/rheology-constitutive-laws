"""Chapter 4: equations of motion and boundary conditions (torsion and inflation)."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import deformation as df
from rheoconst import elastic as el
from rheoconst import equilibrium as eq
from rheoconst import reference as ref

G, C1, C2 = 0.4225, 0.15, 0.06125
R, KAP = 5.0, 2 * np.pi / 100.0


def nh(i1, i2):
    return el.neo_hookean(i1, i2, G)


def mr(i1, i2):
    return el.mooney_rivlin(i1, i2, C1, C2)


def test_torsion_closed_forms():
    assert (eq.torsion_torque(KAP, R, nh), eq.torsion_force(KAP, R, nh)) == pytest.approx(eq.torsion_neo_hookean(KAP, R, G))
    assert (eq.torsion_torque(KAP, R, mr), eq.torsion_force(KAP, R, mr)) == pytest.approx(
        eq.torsion_mooney_rivlin(KAP, R, C1, C2)
    )
    assert eq.torsion_neo_hookean(KAP, R, G)[0] == pytest.approx(26.0619, abs=1e-4)
    r = np.array([0.0, 2.5, 4.0])
    assert eq.torsion_radial_stress(r, KAP, R, nh) == pytest.approx(-0.5 * G * KAP**2 * (R**2 - r**2))
    assert eq.torsion_radial_stress(r, KAP, R, mr) == pytest.approx(-C1 * KAP**2 * (R**2 - r**2))


def test_torsion_grid_converges_second_order():
    exact = eq.torsion_mooney_rivlin(KAP, R, C1, C2)
    errs = []
    for n in (20, 40, 80):
        _, trr, tzz, M, F = ref.torsion_grid(KAP, R, lambda g: el.shear(g, mr), n)
        errs.append((abs(M / exact[0] - 1), abs(F / exact[1] - 1)))
        assert trr[-1] == 0.0 and trr[0] == pytest.approx(-C1 * KAP**2 * R**2, rel=1e-3)
    errs = np.array(errs)
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.05) and errs[1] / errs[2] == pytest.approx(4.0, rel=0.05)


def test_stress_balance_of_twisted_rod():
    def field(x, uniform=False):
        r2 = x[0] ** 2 + x[1] ** 2
        p = G if uniform else G + 0.5 * G * KAP**2 * (R**2 - r2)
        phi = KAP * x[2]
        X = np.array([x[0] * np.cos(phi) + x[1] * np.sin(phi), -x[0] * np.sin(phi) + x[1] * np.cos(phi), x[2]])
        return -p * np.eye(3) + G * df.finger(df.torsion_gradient(X, KAP))

    x = np.array([2.0, 1.5, 30.0])
    assert np.abs(ref.divergence_fd(field, x)).max() < 1e-10
    assert np.linalg.norm(ref.divergence_fd(lambda y: field(y, True), x)) == pytest.approx(G * KAP**2 * 2.5, rel=1e-6)
    n = np.array([0.6, 0.8, 0.0])
    assert np.abs(n @ field(R * n + np.array([0, 0, 12.0]))).max() < 1e-14


def test_thin_tube_and_sphere():
    H0, R0 = 0.5, 20.0
    lam = np.linspace(1.05, 6, 30)
    assert eq.tube_pressure_thin(lam, nh, H0, R0) == pytest.approx(G * H0 / R0 * (1 - lam**-4.0))
    assert eq.sphere_pressure_thin(lam, nh, H0, R0) == pytest.approx(2 * G * H0 / R0 * (1 / lam - lam**-7.0))
    fine = np.linspace(1.2, 1.6, 40001)
    k = eq.sphere_pressure_thin(fine, nh, H0, R0).argmax()
    assert fine[k] == pytest.approx(7 ** (1 / 6), abs=1e-4)
    assert eq.sphere_pressure_thin(fine[k], nh, H0, R0) == pytest.approx((6 / 7) * 7 ** (-1 / 6) * 2 * G * H0 / R0)
    assert np.all(eq.tube_pressure_thin(lam, nh, H0, R0) < G * H0 / R0)


def test_thick_tube_quadrature_grid_and_closed_form():
    A, B, a = 20.0, 30.0, 40.0
    exact = eq.tube_pressure_thick_neo_hookean(a, A, B, G)
    assert eq.tube_pressure_thick(a, A, B, nh) == pytest.approx(exact, rel=1e-13)
    e1 = abs(ref.tube_grid(a, A, B, lambda lam: el.planar(lam, nh)[0], 40) / exact - 1)
    e2 = abs(ref.tube_grid(a, A, B, lambda lam: el.planar(lam, nh)[0], 80) / exact - 1)
    assert e1 / e2 == pytest.approx(4.0, rel=0.05)
    assert eq.tube_outer_radius(a, A, B) ** 2 - a**2 == pytest.approx(B**2 - A**2)
    assert eq.tube_pressure_thick_neo_hookean(1e4 * A, A, B, G) == pytest.approx(G * np.log(B / A), rel=1e-6)


def test_thin_wall_limit_is_second_order_at_midwall():
    errs = []
    for ratio in (1.02, 1.04):
        A, B = 20.0, 20.0 * ratio
        a = 2.0 * A
        Rm = 0.5 * (A + B)
        rm = np.sqrt(Rm**2 + a**2 - A**2)
        errs.append(abs(float(eq.tube_pressure_thin(rm / Rm, nh, B - A, Rm)) / eq.tube_pressure_thick_neo_hookean(a, A, B, G) - 1))
    assert errs[1] / errs[0] == pytest.approx(4.0, rel=0.1) and errs[0] < 1e-4


def test_gent_balloon_has_two_turning_points():
    def ge(i1, i2):
        return el.gent(i1, i2, G, 80.0)

    lam = np.linspace(1.0, 6.4, 54001)
    p = eq.sphere_pressure_thin(lam, ge, 0.5, 20.0)
    turn = np.where(np.sign(np.diff(p)[1:]) != np.sign(np.diff(p)[:-1]))[0]
    assert len(turn) == 2
    assert lam[turn[0] + 1] == pytest.approx(1.4012, abs=2e-3) and lam[turn[1] + 1] == pytest.approx(3.717, abs=2e-3)


def test_bisect_and_gauss_nodes():
    assert eq.bisect(lambda x: x**3 - 2.0, 0.0, 3.0) == pytest.approx(2 ** (1 / 3), rel=1e-12)
    with pytest.raises(ValueError):
        eq.bisect(lambda x: x**2 + 1.0, -1.0, 1.0)
    x, w = eq.gauss_nodes(1.0, 3.0, 8)
    assert np.sum(w) == pytest.approx(2.0) and np.sum(w * x**5) == pytest.approx((3**6 - 1) / 6)
