"""Chapter 8: energy balance and viscous heating."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import reference as ref
from rheoconst import thermal as th


def test_temperature_laws_share_slope_and_value():
    T0, b = 473.0, 0.02
    E = b * th.GAS_CONSTANT * T0**2
    assert th.arrhenius_coefficient(E, T0) == pytest.approx(b)
    assert th.viscosity_exponential(T0, 1000.0, b, T0) == pytest.approx(1000.0)
    assert th.viscosity_arrhenius(T0, 1000.0, E, T0) == pytest.approx(1000.0)
    h = 1e-3
    slope = (np.log(th.viscosity_arrhenius(T0 + h, 1.0, E, T0)) - np.log(th.viscosity_arrhenius(T0 - h, 1.0, E, T0))) / (2 * h)
    assert slope == pytest.approx(-b, rel=1e-6)
    assert th.viscosity_exponential(523.0, 1.0, b, T0) / th.viscosity_arrhenius(523.0, 1.0, E, T0) == pytest.approx(0.909, abs=1e-3)


def test_wlf_change_of_reference():
    C1, C2 = 17.44, 51.6
    c1, c2 = th.wlf_change_reference(C1, C2, 50.0)
    assert (c1, c2) == pytest.approx((8.857, 101.6), abs=1e-3)
    assert c1 * c2 == pytest.approx(C1 * C2)
    for T in (10.0, 60.0, 120.0):
        a = th.wlf_log_shift(T, C1, C2, 0.0) - th.wlf_log_shift(50.0, C1, C2, 0.0)
        assert th.wlf_log_shift(T, c1, c2, 50.0) == pytest.approx(a)
    assert th.wlf_log_shift(-43.0, 8.86, 101.6, 0.0) == pytest.approx(6.501, abs=1e-3)
    with pytest.raises(ValueError):
        th.wlf_log_shift(-60.0, C1, C2, 0.0)


def test_constant_viscosity_profile_and_numbers():
    assert th.couette_constant_viscosity(0.5, 1000.0, 0.1, 0.2) == pytest.approx(6.25)
    assert th.couette_constant_viscosity(np.array([0.0, 1.0]), 1000.0, 0.1, 0.2) == pytest.approx(0.0)
    assert th.nahme_number(0.02, 1000.0, 0.1, 0.2) == pytest.approx(1.0)
    assert th.brinkman_number(1000.0, 0.1, 0.2, 10.0) == pytest.approx(5.0)


def test_exact_solution_satisfies_equations_and_boundary_conditions():
    xi = np.linspace(0, 1, 2001)
    h = xi[1]
    for Na in (0.1, 10.0, 100.0):
        theta, u = th.couette_exact(xi, Na)
        C = float(th.couette_stress_ratio(Na))
        assert theta[[0, -1]] == pytest.approx(0.0, abs=1e-12) and u[[0, -1]] == pytest.approx([0.0, 1.0], abs=1e-12)
        d2 = (theta[:-2] - 2 * theta[1:-1] + theta[2:]) / h**2
        assert d2 + Na * C**2 * np.exp(theta[1:-1]) == pytest.approx(0.0, abs=2e-4 * Na)
        du = np.gradient(u, xi)
        assert du[5:-5] == pytest.approx(C * np.exp(theta[5:-5]), rel=1e-4)
        assert theta.max() == pytest.approx(np.log1p(Na / 8))
    theta, u = th.couette_exact(xi, 0.0)
    assert np.all(theta == 0.0) and u == pytest.approx(xi)


def test_finite_differences_against_exact_solution():
    for Na in (1.0, 10.0, 100.0):
        xi, theta, u, C = ref.couette_heating_fd(Na, 100)
        te, ue = th.couette_exact(xi, Na)
        assert theta == pytest.approx(te, abs=3e-4) and u == pytest.approx(ue, abs=1e-4)
        assert C == pytest.approx(float(th.couette_stress_ratio(Na)), rel=1e-4)
    e1 = abs(ref.couette_heating_fd(10.0, 50)[3] / float(th.couette_stress_ratio(10.0)) - 1)
    e2 = abs(ref.couette_heating_fd(10.0, 100)[3] / float(th.couette_stress_ratio(10.0)) - 1)
    assert e1 / e2 == pytest.approx(4.0, rel=0.05)


def test_stress_ratio_expansion_and_runaway_limit():
    small = np.array([1e-4, 1e-3])
    err = np.abs((1 - small / 12) - th.couette_stress_ratio(small))
    assert np.log10(err[1] / err[0]) == pytest.approx(2.0, abs=1e-3)
    assert th.couette_stress_ratio(0.0) == pytest.approx(1.0)
    lam_c, Na_c = th.critical_stress_parameter()
    assert lam_c == pytest.approx(3.51383, abs=1e-5) and Na_c == pytest.approx(18.21374, abs=1e-4)
    Nas = np.logspace(-1, 3, 4001)
    lam = th.stress_parameter(Nas)
    assert lam.max() == pytest.approx(lam_c, rel=1e-5) and np.all(lam <= lam_c * (1 + 1e-12))


def test_start_up_reaches_steady_state_and_starts_adiabatically():
    t, tmax, C = ref.couette_heating_transient(10.0, 1.0, n=30)
    steady = ref.couette_heating_fd(10.0, 30)
    assert tmax[-1] == pytest.approx(steady[1].max(), rel=1e-4) and C[-1] == pytest.approx(steady[3], rel=1e-4)
    assert tmax[10] == pytest.approx(np.log1p(10.0 * t[10]), rel=0.02)
    assert th.adiabatic_rise(1.0, 0.02, 1000.0, 100.0, 2e6) == pytest.approx(np.log(1.1) / 0.02)
    assert th.adiabatic_rise(1.0, 0.0, 1000.0, 100.0, 2e6) == pytest.approx(5.0)


def test_pressure_dependent_viscosity_in_a_tube():
    a_p = 2e-8
    for dp0 in (5e6, 40e6):
        assert ref.barus_tube_ode(dp0, a_p) == pytest.approx(float(th.barus_inlet_pressure(dp0, a_p)), rel=1e-8)
    assert th.barus_inlet_pressure(1e3, a_p) == pytest.approx(1e3, rel=1e-4)
    assert th.barus_inlet_pressure(2e7, 0.0) == 2e7
    with pytest.raises(ValueError):
        th.barus_inlet_pressure(6e7, a_p)
