"""Chapter 13: convected derivatives, second-order fluid and upper-convected Maxwell model."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import convected as cv
from rheoconst import kinematics as kn
from rheoconst import reference as ref

ETA0, LAM = 1000.0, 1.0


def test_convected_derivatives():
    L = kn.mixed(1.0, 0.3)
    B, dB = ref.finger_history(L, 0.7)
    assert np.abs(cv.upper_convected(B, L, dB)).max() < 1e-7
    Binv = np.linalg.inv(B)
    dBinv = -Binv @ dB @ Binv
    assert np.abs(cv.lower_convected(Binv, L, dBinv)).max() < 1e-7
    assert cv.upper_convected(np.eye(3), kn.shear(1.0)) == pytest.approx(-2 * kn.rate_of_deformation(kn.shear(1.0)))
    with pytest.raises(ValueError):
        cv.upper_convected(np.eye(2), np.eye(2))


def test_second_order_fluid_in_shear_and_extension():
    psi1, psi2 = 2000.0, -400.0
    tau = cv.second_order_stress(kn.shear(0.5), ETA0, psi1, psi2)
    assert cv.material_functions_shear(tau, 0.5) == pytest.approx((ETA0, psi1, psi2))
    e = 0.1
    tu = cv.second_order_stress(kn.uniaxial(e), ETA0, psi1, psi2)
    assert (tu[0, 0] - tu[1, 1]) / e == pytest.approx(3 * ETA0 + 1.5 * (psi1 + 2 * psi2) * e)
    tb = cv.second_order_stress(kn.equibiaxial(e), ETA0, psi1, psi2)
    assert (tb[0, 0] - tb[2, 2]) / e == pytest.approx(6 * ETA0 - 6 * (psi1 + 2 * psi2) * e)
    assert cv.second_order_extension(e, ETA0, psi1, psi2)[0] == pytest.approx(tu[0, 0] - tu[2, 2])
    assert cv.second_order_extension(e, ETA0, psi1, psi2, m=0.0) == pytest.approx((4 * ETA0 * e, 2 * ETA0 * e - 2 * (psi1 + 2 * psi2) * e**2))
    cef = cv.cef_stress(kn.shear(3.0), lambda r: 100.0 / r, lambda r: 10.0 / r**2, lambda r: -1.0 / r**2)
    assert cv.material_functions_shear(cef, 3.0) == pytest.approx((100.0 / 3, 10.0 / 9, -1.0 / 9))


def test_ucm_shear_startup_and_steady():
    t = np.linspace(0.0, 8.0, 161)
    num = cv.integrate_stress(cv.ucm_rate, kn.shear(2.0), t, ETA0, LAM)
    t12, n1 = cv.ucm_startup_shear(t, 2.0, ETA0, LAM)
    assert num[:, 0, 1] == pytest.approx(t12, abs=1e-3) and num[:, 0, 0] - num[:, 1, 1] == pytest.approx(n1, abs=1e-2)
    assert np.abs(num[:, 1, 1]).max() == 0.0 and np.abs(num[:, 2, 2]).max() == 0.0
    for rate in (0.1, 10.0):
        assert cv.material_functions_shear(cv.ucm_steady_stress(kn.shear(rate), ETA0, LAM), rate) == pytest.approx((ETA0, 2 * ETA0 * LAM, 0.0), abs=1e-8)
    c12, cn1 = cv.ucm_cessation_shear(0.0, 2.0, ETA0, LAM)
    assert (c12, cn1) == pytest.approx((2000.0, 8000.0))


def test_runge_kutta_order_and_library():
    exact = float(cv.ucm_startup_shear(4.0, 2.0, ETA0, LAM)[1])
    errs = [abs(cv.integrate_stress(cv.ucm_rate, kn.shear(2.0), np.linspace(0.0, 4.0, n + 1), ETA0, LAM)[-1][0, 0] / exact - 1) for n in (10, 20)]
    assert errs[0] / errs[1] > 14.0

    def L_unsteady(tt):
        return kn.mixed(1.0 + 0.5 * np.sin(2.0 * tt), 0.3) + 0.2 * np.cos(tt) * kn.uniaxial(1.0)

    te = np.linspace(0.0, 2.0, 801)
    own = cv.integrate_stress(cv.ucm_rate, L_unsteady, te, ETA0, LAM)
    lib = ref.stress_ode(cv.ucm_rate, L_unsteady, te[::400], ETA0, LAM)
    assert own[::400] == pytest.approx(lib, rel=1e-8, abs=1e-6)


def test_ucm_uniaxial_extension():
    for x in (0.01, 0.3, 0.45):
        st = cv.ucm_steady_stress(kn.uniaxial(x), ETA0, LAM)
        assert (st[0, 0] - st[1, 1]) / x == pytest.approx(float(cv.ucm_steady_uniaxial(x, ETA0, LAM)))
    assert np.isnan(cv.ucm_steady_uniaxial(0.6, ETA0, LAM))
    assert float(cv.ucm_steady_uniaxial(1e-6, ETA0, LAM)) == pytest.approx(3 * ETA0, rel=1e-5)
    run = cv.integrate_stress(cv.ucm_rate, kn.uniaxial(1.0), np.linspace(0.0, 3.0, 3001), ETA0, LAM)[-1]
    assert run[0, 0] - run[1, 1] == pytest.approx(float(cv.ucm_startup_uniaxial(3.0, 1.0, ETA0, LAM)), rel=1e-9)
    assert float(cv.ucm_startup_uniaxial(2.0, 0.5, ETA0, LAM)) == pytest.approx(2 * ETA0 * 2.0 + ETA0 * (1 - np.exp(-3.0)) / 1.5)
    assert float(cv.ucm_startup_uniaxial(50.0, 0.3, ETA0, LAM)) == pytest.approx(float(cv.ucm_steady_uniaxial(0.3, ETA0, LAM)), rel=1e-8)


def test_second_order_limit_of_ucm():
    L0 = np.array([[0.3, 1.0, 0.2], [0.1, -0.5, 0.4], [0.0, 0.3, 0.2]])
    d = []
    for eps in (0.05, 0.025):
        su = cv.ucm_steady_stress(eps * L0, ETA0, LAM)
        d.append((np.abs(su - 2 * ETA0 * kn.rate_of_deformation(eps * L0)).max(), np.abs(su - cv.second_order_stress(eps * L0, ETA0, 2 * ETA0 * LAM, 0.0)).max()))
    assert np.log2(d[0][0] / d[1][0]) == pytest.approx(2.0, abs=0.05) and np.log2(d[0][1] / d[1][1]) == pytest.approx(3.0, abs=0.1)


def test_frame_invariance_and_rigid_rotation():
    Omega, rate = 1.5, 2.0

    def Q_of(tt):
        c, s = np.cos(Omega * tt), np.sin(Omega * tt)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    tr = np.linspace(0.0, 2.0, 401)
    lab = cv.integrate_stress(cv.ucm_rate, kn.shear(rate), tr, ETA0, LAM)
    rot = cv.integrate_stress(cv.ucm_rate, lambda tt: kn.rotation(Omega) + Q_of(tt) @ kn.shear(rate) @ Q_of(tt).T, tr, ETA0, LAM)
    assert rot[-1] == pytest.approx(Q_of(2.0) @ lab[-1] @ Q_of(2.0).T, abs=1e-4)
    low = cv.integrate_stress(cv.lcm_rate, lambda tt: kn.rotation(Omega) + Q_of(tt) @ kn.shear(rate) @ Q_of(tt).T, tr, ETA0, LAM)
    lab_low = cv.integrate_stress(cv.lcm_rate, kn.shear(rate), tr, ETA0, LAM)
    assert low[-1] == pytest.approx(Q_of(2.0) @ lab_low[-1] @ Q_of(2.0).T, abs=1e-4)
    turn = cv.integrate_stress(cv.ucm_rate, kn.rotation(1.0), np.linspace(0.0, 0.5 * np.pi, 201), ETA0 * 1e9, 1e9, tau0=np.diag([1000.0, 0.0, 0.0]))
    assert turn[-1] == pytest.approx(np.diag([0.0, 1000.0, 0.0]), abs=1e-3)


def test_neo_hookean_limit_modes_and_lower_convected():
    gamma, fast = 2.0, 1.0e4
    step = cv.integrate_stress(cv.ucm_rate, kn.shear(fast), np.linspace(0.0, gamma / fast, 201), ETA0, LAM)[-1]
    assert step[0, 1] == pytest.approx(ETA0 / LAM * gamma, rel=1e-3) and step[0, 0] == pytest.approx(ETA0 / LAM * gamma**2, rel=1e-3)
    two = cv.integrate_stress(cv.ucm_rate, kn.shear(1.0), np.linspace(0.0, 2.0, 2001), [100.0, 30.0], [1.0, 0.1])[-1]
    parts = [cv.ucm_startup_shear(2.0, 1.0, e, l) for e, l in ((100.0, 1.0), (30.0, 0.1))]
    assert two[0, 1] == pytest.approx(sum(float(p[0]) for p in parts), rel=1e-9)
    low = cv.integrate_stress(cv.lcm_rate, kn.shear(2.0), np.linspace(0.0, 40.0, 4001), ETA0, LAM)[-1]
    assert cv.material_functions_shear(low, 2.0) == pytest.approx((ETA0, 2 * ETA0 * LAM, -2 * ETA0 * LAM), rel=1e-6)
