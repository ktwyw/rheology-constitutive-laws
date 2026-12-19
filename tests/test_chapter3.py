"""Chapter 3: neo-Hookean and general elastic solids."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import deformation as df
from rheoconst import elastic as el
from rheoconst import reference as ref

G, C1, C2, JM = 0.4225, 0.15, 0.06125, 80.0
MU, AL = [0.63, 0.0012, -0.01], [1.3, 5.0, -2.0]


def nh(i1, i2):
    return el.neo_hookean(i1, i2, G)


def mr(i1, i2):
    return el.mooney_rivlin(i1, i2, C1, C2)


def ge(i1, i2):
    return el.gent(i1, i2, G, JM)


def _dev(T):
    return T - np.trace(T) / 3 * np.eye(3)


def test_neo_hookean_uniaxial_and_shear():
    lam = np.array([0.5, 1.5, 3.0])
    true, eng = el.uniaxial(lam, nh)
    assert true == pytest.approx(G * (lam**2 - 1 / lam)) and eng == pytest.approx(G * (lam - lam**-2.0))
    assert el.uniaxial(1 + 1e-5, nh)[0] / 1e-5 == pytest.approx(3 * G, rel=1e-6)
    t12, n1, n2 = el.shear(1.7, nh)
    assert (t12, n1, n2) == pytest.approx((G * 1.7, G * 1.7**2, 0.0))
    T = el.cauchy_stress(df.simple_shear(1.7), nh, p=G)
    assert T[1, 1] == pytest.approx(0.0) and T[0, 1] == pytest.approx(t12) and T[0, 0] - T[1, 1] == pytest.approx(n1)


def test_mooney_rivlin_closed_forms_against_tensor():
    for lam in (0.6, 1.4, 2.5):
        T = el.cauchy_stress(df.uniaxial(lam), mr)
        assert T[0, 0] - T[1, 1] == pytest.approx(el.uniaxial(lam, mr)[0])
        assert el.uniaxial(lam, mr)[0] == pytest.approx((2 * C1 + 2 * C2 / lam) * (lam**2 - 1 / lam))
        T = el.cauchy_stress(df.equibiaxial(lam), mr)
        assert T[0, 0] - T[2, 2] == pytest.approx(el.equibiaxial(lam, mr)[0])
        T = el.cauchy_stress(df.planar(lam), mr)
        assert (T[0, 0] - T[1, 1], T[2, 2] - T[1, 1]) == pytest.approx(el.planar(lam, mr))
    t12, n1, n2 = el.shear(0.9, mr)
    assert (t12, n1, n2) == pytest.approx((2 * (C1 + C2) * 0.9, 2 * (C1 + C2) * 0.81, -2 * C2 * 0.81))
    T = el._shear_check(0.9, mr)
    assert (T[0, 1], T[0, 0] - T[1, 1], T[1, 1] - T[2, 2]) == pytest.approx((t12, n1, n2))


def test_stress_from_numerical_derivative_of_energy():
    rng = np.random.default_rng(0)
    for _ in range(10):
        l1, l2 = np.exp(rng.normal(scale=0.3, size=2))
        F = ref.random_rotation(rng) @ np.diag([l1, l2, 1 / (l1 * l2)]) @ ref.random_rotation(rng)
        for m in (nh, mr, ge):
            fd = ref.cauchy_stress_fd(lambda F, m=m: float(m(*ref.isochoric_invariants(F))[0]), F)
            assert fd == pytest.approx(_dev(el.extra_stress(F, m)), abs=1e-7)


def test_work_of_extension_equals_strain_energy():
    for L in (1.5, 3.0, 5.0):
        for m in (nh, mr, ge):
            w = ref.work_quadrature(lambda lam, m=m: el.uniaxial(lam, m)[1], L)
            assert w == pytest.approx(float(m(L**2 + 2 / L, 2 * L + L**-2.0)[0]), rel=1e-12)
        w = ref.work_quadrature(lambda lam: el.ogden_uniaxial(lam, MU, AL)[1], L)
        assert w == pytest.approx(el.ogden_energy([L, L**-0.5, L**-0.5], MU, AL), rel=1e-12)


def test_gent_limit_and_reduction_to_neo_hookean():
    assert el.uniaxial(2.0, lambda a, b: el.gent(a, b, G, 1e9))[0] == pytest.approx(el.uniaxial(2.0, nh)[0], rel=1e-8)
    lam = 6.5341
    assert el.uniaxial(lam, ge)[0] / el.uniaxial(lam, nh)[0] == pytest.approx(2.0, rel=1e-4)
    with pytest.raises(ValueError):
        el.uniaxial(9.2, ge)
    assert el.shear(2.0, ge)[0] / (G * 2.0) == pytest.approx(1 / (1 - 4 / JM))


def test_ogden_special_cases_and_modulus():
    lam = np.linspace(0.5, 4, 9)
    assert el.ogden_uniaxial(lam, [G], [2.0])[0] == pytest.approx(el.uniaxial(lam, nh)[0])
    assert el.ogden_uniaxial(lam, [2 * C1, -2 * C2], [2.0, -2.0])[0] == pytest.approx(el.uniaxial(lam, mr)[0])
    assert el.ogden_equibiaxial(lam, [2 * C1, -2 * C2], [2.0, -2.0])[1] == pytest.approx(el.equibiaxial(lam, mr)[1])
    assert el.ogden_shear_modulus(MU, AL) == pytest.approx(0.4225)
    eps = 1e-6
    assert el.ogden_uniaxial(1 + eps, MU, AL)[0] / eps == pytest.approx(3 * 0.4225, rel=1e-4)
    t = el.ogden_principal([2.0, 0.5, 1.0], [G], [2.0])
    assert t[0] - t[1] == pytest.approx(el.planar(2.0, nh)[0])


def test_cayley_hamilton_and_rivlin_cube():
    rng = np.random.default_rng(1)
    for _ in range(50):
        F = np.eye(3) + 0.5 * rng.normal(size=(3, 3))
        B = F @ F.T
        scale = np.abs(B @ B @ B).max()
        assert np.abs(el.cayley_hamilton_residual(B)).max() < 1e-12 * scale
        assert np.abs(el.rivlin_cube(B) - B @ B @ B).max() < 1e-10 * scale


def test_mooney_fit_recovers_constants():
    lam = np.linspace(1.1, 4.0, 25)
    c1, c2 = el.fit_mooney_rivlin(lam, el.uniaxial(lam, mr)[1])
    assert (c1, c2) == pytest.approx((C1, C2), rel=1e-10)
    rng = np.random.default_rng(2)
    fits = np.array([el.fit_mooney_rivlin(lam, el.uniaxial(lam, mr)[1] * (1 + 0.02 * rng.normal(size=lam.size))) for _ in range(200)])
    assert fits.mean(axis=0) == pytest.approx((C1, C2), abs=0.002)
    assert np.corrcoef(fits.T)[0, 1] < -0.8
