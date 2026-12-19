"""Chapter 10: small-strain material functions and their interconversion."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import lve
from rheoconst import matfunc as mf
from rheoconst import reference as ref

LAM = np.array([1.0e3, 1.0e2, 1.0e1, 1.0, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4])
G = np.array([1.00, 1.80e2, 1.89e3, 9.80e3, 2.67e4, 5.86e4, 9.48e4, 1.29e5])


def test_dynamic_moduli_values_and_limits():
    g1, g2 = mf.dynamic_moduli(1.0, G, LAM)
    assert (float(g1), float(g2)) == pytest.approx((7222.58, 8426.14), abs=0.01)
    eta0, Je0 = lve.zero_shear_viscosity(G, LAM), lve.steady_state_compliance(G, LAM)
    assert eta0 == pytest.approx(51063.7) and Je0 == pytest.approx(1.1502e-3, rel=1e-4)
    a, b = mf.dynamic_moduli(1e-6, G, LAM)
    assert b / 1e-6 == pytest.approx(eta0, rel=1e-5) and a / b**2 == pytest.approx(Je0, rel=1e-5)
    assert mf.dynamic_moduli(1e9, G, LAM)[0] == pytest.approx(G.sum(), rel=1e-6)
    assert mf.dynamic_moduli(0.3, [1.0], [1.0], Ge=5.0)[0] == pytest.approx(5.0 + 0.09 / 1.09)
    e1, e2, ea = mf.complex_viscosity(2.0, G, LAM)
    assert ea == pytest.approx(np.hypot(e1, e2)) and mf.loss_tangent(2.0, G, LAM) == pytest.approx(e1 / e2)
    assert mf.crossover_frequencies(G, LAM) == pytest.approx([1.604], abs=1e-3)


def test_fourier_quadrature_of_the_modulus():
    for w in (0.1, 10.0):
        q1, q2 = ref.moduli_fourier(w, lambda x: float(lve.relaxation_modulus(x, G, LAM)), 3.0e4)
        a1, a2 = mf.dynamic_moduli(w, G, LAM)
        assert (q1, q2) == pytest.approx((float(a1), float(a2)), rel=1e-9)


def test_time_domain_oscillation_and_dissipation():
    w0, gamma0, n_per = 10.0, 0.01, 200
    period = 2 * np.pi / w0
    t = np.arange(0, 100 * n_per + 1) * period / n_per
    s = lve.stress_maxwell_modes(t, gamma0 * np.sin(w0 * t), G, LAM)
    last = slice(-n_per - 1, None)
    f1, f2 = mf.oscillation_fit(t[last], s[last], w0, gamma0)
    a1, a2 = (float(x) for x in mf.dynamic_moduli(w0, G, LAM))
    assert (f1, f2) == pytest.approx((a1, a2), rel=1e-3)
    gam = gamma0 * np.sin(w0 * t[last])
    loop = np.sum(0.5 * (s[last][1:] + s[last][:-1]) * np.diff(gam))
    assert loop == pytest.approx(float(mf.dissipation_per_cycle(gamma0, a2)), rel=1e-3)


def test_retardation_spectrum_properties():
    Jg, J, tau, fluidity = mf.retardation_spectrum(G, LAM)
    assert J.size == 7 and np.all(J > 0)
    assert np.all((np.sort(LAM)[:-1] < np.sort(tau)) & (np.sort(tau) < np.sort(LAM)[1:]))
    assert Jg == pytest.approx(1.0 / G.sum()) and fluidity == pytest.approx(1.0 / 51063.7)
    assert Jg + J.sum() == pytest.approx(lve.steady_state_compliance(G, LAM), rel=1e-10)
    assert tau.max() == pytest.approx(981.24, abs=0.01)
    Jg1, J1, tau1, fl1 = mf.retardation_spectrum([2.0e3], [0.5])
    assert J1.size == 0 and mf.creep_compliance(3.0, [2.0e3], [0.5]) == pytest.approx(1 / 2.0e3 + 3.0 / 1.0e3)
    with pytest.raises(ValueError):
        mf.retardation_spectrum([1.0, 2.0], [1.0, 1.0])


def test_convolution_identity_liquid_and_solid():
    for t in (1e-3, 1.0, 1e3):
        assert ref.convolution_identity(t, G, LAM) == pytest.approx(t, rel=1e-10)
    assert ref.convolution_identity(3.0, [1.0e5], [1.0], 1.0e4) == pytest.approx(3.0, rel=1e-10)
    Jg, J, tau, fluidity = mf.retardation_spectrum([1.0e5], [1.0], Ge=1.0e4)
    assert tau == pytest.approx([11.0]) and fluidity == 0.0 and Jg + J.sum() == pytest.approx(1.0e-4)


def test_creep_stepping_and_recovery():
    t = np.concatenate([[0.0], np.logspace(-5, 3, 1600)])
    g = mf.creep_by_stepping(t, np.ones_like(t), G, LAM)
    assert g[1:] == pytest.approx(mf.creep_compliance(t[1:], G, LAM), rel=3e-4)
    assert g[0] == pytest.approx(1.0 / G.sum())
    t_on, t_off = np.concatenate([[0.0], np.logspace(-5, 0, 600) * 300.0]), np.logspace(-5, 5, 1500)
    tt = np.concatenate([t_on, 300.0 + t_off])
    on = np.arange(tt.size) < t_on.size
    gam = mf.creep_by_stepping(tt, np.where(on, 1000.0, 0.0), G, LAM)
    assert gam[-1] == pytest.approx(1000.0 * 300.0 / 51063.7, rel=1e-3)
    assert gam[t_on.size - 1] - gam[-1] == pytest.approx(1000.0 * float(mf.recoverable_compliance(300.0, G, LAM)), rel=2e-3)
    assert mf.recoverable_compliance(1e7, G, LAM) == pytest.approx(lve.steady_state_compliance(G, LAM))


def test_kramers_kronig():
    for w in (0.01, 1.0, 100.0):
        kk = ref.kramers_kronig_storage(w, lambda x: float(mf.dynamic_moduli(x, G, LAM)[1]))
        assert kk == pytest.approx(float(mf.dynamic_moduli(w, G, LAM)[0]), rel=1e-6)


def test_approximate_conversion_and_critical_gel():
    t = np.logspace(-4, 0, 41)
    assert np.abs(mf.ninomiya_ferry(t, G, LAM) / lve.relaxation_modulus(t, G, LAM) - 1).max() < 0.035
    assert abs(float(mf.ninomiya_ferry(1e3, G, LAM)) / float(lve.relaxation_modulus(1e3, G, LAM)) - 1) > 0.5
    g1, g2 = mf.critical_gel_moduli(1.0, 1000.0, 0.5)
    assert float(g1) == pytest.approx(1000.0 * np.sqrt(np.pi) * np.cos(np.pi / 4)) and float(g2) == pytest.approx(float(g1))
    import math

    Gk, lk = lve.spectrum_to_modes(lambda x: 1000.0 * x**-0.5 / math.gamma(0.5), 1e-6, 1e6, 4)
    m1, m2 = mf.dynamic_moduli(1.0, Gk, lk)
    assert (float(m1), float(m2)) == pytest.approx((float(g1), float(g2)), rel=2e-3)
    with pytest.raises(ValueError):
        mf.critical_gel_moduli(1.0, 1.0, 1.0)
