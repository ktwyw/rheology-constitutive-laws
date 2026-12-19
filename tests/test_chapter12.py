"""Chapter 12: nonlinear phenomena of the model melt."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import lve
from rheoconst import matfunc as mf
from rheoconst import phenomena as ph
from rheoconst import reference as ref

LAM = np.array([1.0e3, 1.0e2, 1.0e1, 1.0, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4])
G = np.array([1.00, 1.80e2, 1.89e3, 9.80e3, 2.67e4, 5.86e4, 9.48e4, 1.29e5])


def test_damping_function():
    assert ph.damping(0.0) == pytest.approx(1.0)
    assert ph.damping(1.0) == pytest.approx(0.57 * np.exp(-0.31) + 0.43 * np.exp(-0.106))
    assert ph.damping(-2.0) == pytest.approx(ph.damping(2.0))
    assert ph.damping(3.0, ((1.0, 0.18),)) == pytest.approx(np.exp(-0.54))
    with pytest.raises(ValueError):
        ph.damping(1.0, ((0.5, 0.1),))


def test_low_rate_limits_and_linear_data():
    eta0 = lve.zero_shear_viscosity(G, LAM)
    e, p = ph.steady_shear(1e-8, G, LAM)
    assert float(e) == pytest.approx(eta0, rel=1e-6) and float(p) == pytest.approx(ph.psi1_zero(G, LAM), rel=1e-5)
    assert ph.psi1_zero(G, LAM) == pytest.approx(2 * eta0**2 * lve.steady_state_compliance(G, LAM))
    w = 1e-6
    assert 2 * float(mf.dynamic_moduli(w, G, LAM)[0]) / w**2 == pytest.approx(ph.psi1_zero(G, LAM), rel=1e-5)
    assert float(ph.weissenberg_number(1.0, G, LAM)) == pytest.approx(58.73, abs=0.01)


def test_steady_values_and_thinning():
    e, p = ph.steady_shear(np.array([1.0, 100.0]), G, LAM)
    assert e == pytest.approx([12570.5, 902.9], rel=1e-4) and p == pytest.approx([3.4486e4, 43.442], rel=1e-4)
    r = np.logspace(-3, 3, 30)
    e, p = ph.steady_shear(r, G, LAM)
    assert np.all(np.diff(e) < 0) and np.all(np.diff(p) < 0)


def test_startup_closed_form_against_quadrature():
    for t, rate in ((1.0, 1.0), (30.0, 0.1), (0.02, 100.0)):
        a = ph.startup_shear(t, rate, G, LAM)
        b = ref.factorable_shear_quad(t, rate, G, LAM, ph.damping)
        assert float(a[0]) * rate == pytest.approx(b[0], rel=1e-10) and float(a[1]) * rate**2 == pytest.approx(b[1], rel=1e-10)
    t = np.array([1e-9, 1e-6])
    assert ph.startup_shear(t, 1.0, G, LAM)[0] == pytest.approx(lve.startup_viscosity(t, G, LAM), rel=1e-5)


def test_startup_limits_and_cessation():
    for rate in (0.1, 10.0):
        es, ps = ph.steady_shear(rate, G, LAM)
        el, pl = ph.startup_shear(5.0e4, rate, G, LAM)
        ec, pc = ph.cessation_shear(0.0, rate, G, LAM)
        assert (float(el), float(pl)) == pytest.approx((float(es), float(ps)), rel=1e-10)
        assert (float(ec), float(pc)) == pytest.approx((float(es), float(ps)), rel=1e-12)
    slow = ph.cessation_shear(np.array([1.0, 50.0]), 1e-9, G, LAM)[0]
    assert slow == pytest.approx(lve.cessation_viscosity(np.array([1.0, 50.0]), G, LAM), rel=1e-6)


def test_overshoot_at_the_maximum_of_gamma_h():
    gg = np.linspace(0.01, 40.0, 400001)
    g_tau, g_n1 = gg[np.argmax(gg * ph.damping(gg))], gg[np.argmax(gg**2 * ph.damping(gg))]
    assert g_tau == pytest.approx(6.185, abs=2e-3) and g_n1 == pytest.approx(17.69, abs=0.01)
    for rate in (1.0, 100.0):
        (s1, m1), (s2, m2) = ph.overshoot(rate, G, LAM)
        assert s1 == pytest.approx(g_tau, rel=3e-3) and s2 == pytest.approx(g_n1, rel=3e-3)
        assert m1 > 1.05 and m2 > m1
    (s1, _), (s2, _) = ph.overshoot(10.0, G, LAM, ((1.0, 0.18),))
    assert s1 == pytest.approx(1 / 0.18, rel=3e-3) and s2 == pytest.approx(2 / 0.18, rel=3e-3)


def test_rules():
    tau, n1 = ph.step_strain(np.array([0.01, 10.0]), 3.0, G, LAM)
    assert n1 / tau == pytest.approx(3.0)
    fast = 1.0e7
    e, p = ph.startup_shear(2.0 / fast, fast, G, LAM)
    assert float(p) * fast / float(e) == pytest.approx(2.0, rel=1e-3)
    r = np.logspace(-2, 2, 9)
    eta = ph.steady_shear(r, G, LAM)[0]
    assert np.all(np.abs(ph.cox_merz(r, G, LAM) / eta - 1) < 0.21)
    assert np.all(np.abs(ph.gleissle_mirror(r, G, LAM) / eta - 1) < 0.12)
    assert float(ph.laun_rule(1e-5, G, LAM)) == pytest.approx(ph.psi1_zero(G, LAM), rel=1e-2)


def test_uniaxial_extension():
    t = np.array([1.0, 100.0])
    assert ph.uniaxial_startup(t, 1e-6, G, LAM) == pytest.approx(3 * lve.startup_viscosity(t, G, LAM), rel=1e-4)
    val = ph.uniaxial_startup(3.0, 1.0, G, LAM)
    assert val == pytest.approx(ref.factorable_uniaxial_quad(3.0, 1.0, G, LAM, ph.damping, 0.032), rel=1e-10)
    assert val / (3 * float(lve.startup_viscosity(3.0, G, LAM))) == pytest.approx(6.017, abs=2e-3)
    assert isinstance(val, float)
