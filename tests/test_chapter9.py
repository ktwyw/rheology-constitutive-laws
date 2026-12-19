"""Chapter 9: general linear viscoelastic model."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import lve
from rheoconst import reference as ref

LAM = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
G = np.array([2.0e5, 1.0e5, 1.0e4, 1.0e2, 10.0])


def strain(t):
    return 0.02 * t + 0.05 * np.sin(2.0 * t)


def strain_rate(t):
    return 0.02 + 0.10 * np.cos(2.0 * t)


def test_mode_sums():
    assert lve.zero_shear_viscosity(G, LAM) == pytest.approx(24000.0)
    assert lve.relaxation_modulus(0.0, G, LAM) == pytest.approx(310110.0)
    lam_n, lam_w = lve.mean_relaxation_times(G, LAM)
    assert lam_n == pytest.approx(24000.0 / 310110.0) and lam_w == pytest.approx(121020.0 / 24000.0)
    assert lve.steady_state_compliance(G, LAM) == pytest.approx(121020.0 / 24000.0**2)
    assert lve.relaxation_modulus(1e9, G, LAM, Ge=500.0) == pytest.approx(500.0)
    with pytest.raises(ValueError):
        lve.modes([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        lve.modes([1.0], [0.0])


def test_memory_function_is_minus_derivative_of_modulus():
    s = np.logspace(-3, 2, 30)
    h = 1e-6 * s
    num = -(lve.relaxation_modulus(s + h, G, LAM) - lve.relaxation_modulus(s - h, G, LAM)) / (2 * h)
    assert lve.memory_function(s, G, LAM) == pytest.approx(num, rel=1e-6)


def test_startup_and_cessation():
    t = np.logspace(-3, 3, 50)
    assert lve.startup_viscosity(t, G, LAM) + lve.cessation_viscosity(t, G, LAM) == pytest.approx(24000.0)
    assert lve.startup_viscosity(0.0, G, LAM) == pytest.approx(0.0, abs=1e-12)
    h = 1e-6 * t
    dG = (lve.startup_viscosity(t + h, G, LAM) - lve.startup_viscosity(t - h, G, LAM)) / (2 * h)
    assert dG == pytest.approx(lve.relaxation_modulus(t, G, LAM), rel=1e-5)
    assert np.all(np.diff(lve.startup_viscosity(t, G, LAM)) > 0)


def test_two_algorithms_converge_to_quadrature():
    exact = ref.boltzmann_quad(strain_rate, 5.0, G, LAM)
    assert exact == pytest.approx(-1023.9648, abs=1e-3)
    errs = []
    for n in (400, 800):
        tt = np.linspace(0.0, 5.0, n + 1)
        errs.append((abs(lve.stress_boltzmann(tt, strain(tt), G, LAM)[-1] / exact - 1),
                     abs(lve.stress_maxwell_modes(tt, strain(tt), G, LAM)[-1] / exact - 1)))
    assert errs[0][0] / errs[1][0] == pytest.approx(4.0, rel=0.1)
    assert errs[0][1] / errs[1][1] == pytest.approx(4.0, rel=0.1)
    assert errs[1][1] < 1e-4 < errs[1][0]


def test_mode_update_is_exact_for_ramps_and_stable_for_long_steps():
    tt = np.array([0.0, 0.3, 5.0, 400.0])
    s = lve.stress_maxwell_modes(tt, 0.01 * tt, G, LAM)
    assert s == pytest.approx(0.01 * lve.startup_viscosity(tt, G, LAM), rel=1e-12, abs=1e-12)
    te = np.linspace(0.0, 2.0, 5)
    ode = ref.maxwell_ode(strain_rate, te, G, LAM)
    quad = [ref.boltzmann_quad(strain_rate, x, G, LAM) for x in te[1:]]
    assert ode[1:] == pytest.approx(quad, rel=1e-8)


def test_superposition_and_solid():
    ta = np.linspace(0.0, 3.0, 301)
    ga, gb = 0.03 * ta**2, 0.05 * np.sin(2.0 * ta)
    sa, sb, sab = (lve.stress_maxwell_modes(ta, g, G, LAM) for g in (ga, gb, 2 * ga + 3 * gb))
    assert sab == pytest.approx(2 * sa + 3 * sb, rel=1e-12, abs=1e-9)
    solid = lve.stress_maxwell_modes(ta, 0.01 * ta, G, LAM, Ge=500.0)
    assert solid == pytest.approx(0.01 * (lve.startup_viscosity(ta, G, LAM) + 500.0 * ta), rel=1e-12, abs=1e-12)
    tg = np.concatenate([[0.0], np.linspace(1e-6, 0.5, 200), np.linspace(0.5 + 1e-6, 2.0, 300)])
    gs = np.where((tg > 0) & (tg <= 0.5), 0.1, 0.0)
    s = lve.stress_boltzmann(tg, gs, G, LAM)
    assert s[-1] == pytest.approx(0.1 * (lve.relaxation_modulus(2.0, G, LAM) - lve.relaxation_modulus(1.5, G, LAM)), rel=1e-3)
    with pytest.raises(ValueError):
        lve.stress_boltzmann([0.0, 1.0, 1.0], [0.0, 0.1, 0.2], G, LAM)


def test_box_spectrum_discretisation():
    H0 = 1.0e4
    t_in = np.logspace(-1, 1, 41)
    errs = []
    for per_decade in (1, 2, 8):
        Gk, lk = lve.spectrum_to_modes(lambda x: H0 + 0.0 * x, 1e-2, 1e2, per_decade)
        assert Gk.size == 4 * per_decade and Gk.sum() == pytest.approx(H0 * np.log(1e4))
        errs.append(np.abs(lve.relaxation_modulus(t_in, Gk, lk) / ref.box_spectrum_modulus(t_in, H0, 1e-2, 1e2) - 1).max())
    assert errs[0] == pytest.approx(0.0276, abs=1e-3) and errs[1] < 3e-3 and errs[2] < 2e-4
    assert ref.box_spectrum_modulus(1.0, H0, 1e-2, 1e2) == pytest.approx(H0 * (np.log(100.0) - 0.5772), rel=3e-3)


def test_rouse_modes_and_shift():
    Gr, lr = lve.rouse_modes(100.0, 1.0, 2000)
    assert lve.zero_shear_viscosity(Gr, lr) == pytest.approx(np.pi**2 / 6 * 100.0, rel=1e-3)
    assert lve.relaxation_modulus(1e-3, Gr, lr) == pytest.approx(50.0 * (np.sqrt(np.pi / 1e-3) - 1.0), rel=1e-3)
    Gs, ls = lve.shift_modes(G, LAM, 0.1)
    assert lve.zero_shear_viscosity(Gs, ls) == pytest.approx(2400.0)
    assert lve.relaxation_modulus(0.3, Gs, ls) == pytest.approx(lve.relaxation_modulus(3.0, G, LAM))
    with pytest.raises(ValueError):
        lve.shift_modes(G, LAM, 0.0)
