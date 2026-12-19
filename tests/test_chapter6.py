"""Chapter 6: generalised Newtonian liquids."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import gnf
from rheoconst import kinematics as kn
from rheoconst import reference as ref

ETA0, K, N = 45000.0, 2.5, 0.4
M = ETA0 * K ** (N - 1)


def visc(g):
    return gnf.cross(g, ETA0, 0.0, K, N)


def visc_pl(g):
    return gnf.power_law(g, M, N)


def rate_cross(tau):
    return gnf.rate_from_stress(tau, visc)


def test_viscosity_models_and_limits():
    assert visc(1e-9) == pytest.approx(ETA0, rel=1e-4)
    assert visc(1e6) == pytest.approx(visc_pl(1e6), rel=1e-3)
    g = np.logspace(-3, 4, 30)
    assert gnf.carreau_yasuda(g, ETA0, 0.0, K, N, a=1 - N) == pytest.approx(visc(g))
    assert gnf.carreau_yasuda(1e5, ETA0, 10.0, K, N) > 10.0
    assert gnf.cross(1e12, 100.0, 2.0, 1.0, 0.3) == pytest.approx(2.0, rel=1e-6)
    assert gnf.ellis_viscosity(18000.0, ETA0, 18000.0, 2.5) == pytest.approx(ETA0 / 2)
    tau = np.array([-2e4, 5e3, 1e5])
    assert gnf.ellis_rate(tau, ETA0, 18000.0, 2.5) * gnf.ellis_viscosity(tau, ETA0, 18000.0, 2.5) == pytest.approx(tau)


def test_reiner_rivlin_normal_stresses():
    T = gnf.reiner_rivlin(kn.shear(2.0), 1.0, 0.5)
    assert T[0, 1] == pytest.approx(2.0) and T[0, 0] - T[1, 1] == pytest.approx(0.0) and T[1, 1] - T[2, 2] == pytest.approx(2.0)


def test_tensor_law_and_trouton_ratio():
    rng = np.random.default_rng(0)
    L = rng.normal(size=(3, 3))
    L -= np.trace(L) / 3 * np.eye(3)
    Q = ref.random_rotation(rng)
    T = gnf.stress_tensor(L, visc)
    assert gnf.stress_tensor(Q @ L @ Q.T, visc) == pytest.approx(Q @ T @ Q.T)
    assert np.sqrt(0.5 * np.sum(T * T)) == pytest.approx(visc(kn.shear_rate(L)) * kn.shear_rate(L))
    Tu = gnf.stress_tensor(kn.uniaxial(1.0), visc_pl)
    assert (Tu[0, 0] - Tu[1, 1]) / visc_pl(np.sqrt(3.0)) == pytest.approx(3.0)
    assert gnf.stress_tensor(kn.shear(3.0), visc_pl)[0, 1] == pytest.approx(M * 3.0**N)


def test_rate_from_stress_inverts_the_flow_curve():
    tau = np.logspace(-3, 9, 50)
    r = rate_cross(tau)
    assert visc(r) * r == pytest.approx(tau, rel=1e-12)
    assert rate_cross(np.array([-1e4]))[0] == pytest.approx(-rate_cross(np.array([1e4]))[0])
    assert rate_cross(np.array([0.0]))[0] == 0.0


def test_tube_power_law_closed_form_quadrature_and_finite_volumes():
    tw, R = 1.0e5, 1.0e-3
    Q, gw, vel = gnf.tube_power_law(tw, R, M, N)
    rate_pl = lambda t: (t / M) ** (1 / N)
    assert gnf.tube_flow_rate(tw, R, rate_pl) == pytest.approx(Q, rel=1e-9)
    assert gnf.tube_velocity(np.array([0.0, 0.5e-3]), tw, R, rate_pl) == pytest.approx(vel(np.array([0.0, 0.5e-3])), rel=1e-9)
    assert gw == pytest.approx(4 * Q / (np.pi * R**3) * (0.75 + 0.25 / N))
    assert ref.tube_fv(2 * tw / R, R, visc_pl, 100)[2] == pytest.approx(Q, rel=5e-4)
    assert gnf.tube_power_law(tw, R, 10.0, 1.0)[0] == pytest.approx(np.pi * R**3 * tw / (4 * 10.0))


def test_cross_tube_flow_limits_and_finite_volumes():
    R = 1.0e-3
    assert gnf.tube_flow_rate(1.0, R, rate_cross) == pytest.approx(np.pi * R**3 / (4 * ETA0), rel=5e-3)
    assert gnf.tube_flow_rate(3e7, R, rate_cross) == pytest.approx(gnf.tube_power_law(3e7, R, M, N)[0], rel=1e-3)
    Qq = gnf.tube_flow_rate(1e5, R, rate_cross)
    e1 = abs(ref.tube_fv(2e8, R, visc, 50)[2] / Qq - 1)
    e2 = abs(ref.tube_fv(2e8, R, visc, 100)[2] / Qq - 1)
    assert e1 / e2 == pytest.approx(4.0, rel=0.1) and e2 < 5e-4


def test_slit_and_wall_shear_rate_correction():
    tw, B = 5.0e4, 2.0e-3
    q, gw = gnf.slit_power_law(tw, B, M, N)
    assert gnf.slit_flow_rate(tw, B, lambda t: (t / M) ** (1 / N)) == pytest.approx(q, rel=1e-9)
    assert gw == pytest.approx(6 * q / B**2 * (2 / 3 + 1 / (3 * N)))
    R = 1.0e-3
    tws = np.logspace(3, 6, 97)
    Qs = np.array([gnf.tube_flow_rate(t, R, rate_cross) for t in tws])
    gw_est = gnf.wall_shear_rate_tube(Qs, tws, R)
    assert gw_est[1:-1] == pytest.approx(rate_cross(tws[1:-1]), rel=1e-3)


def test_cross_flow_enhancement():
    B, G = 2.0e-3, 5.0e7
    q0 = gnf.slit_power_law(G * B / 2, B, M, N)[0]
    assert gnf.cross_flow_slit(G, 0.0, B, M, N)[0] == pytest.approx(q0, rel=1e-6)
    q, td = gnf.cross_flow_slit(G, 1.0e-2, B, M, N)
    assert q / q0 == pytest.approx(1.920, abs=2e-3) and td > 0
    assert ref.cross_flow_fv(G, 1.0e-2, B, visc_pl, 100) == pytest.approx(q, rel=1e-3)
    qn = gnf.cross_flow_slit(G, 0.1, B, 1000.0, 1.0)[0]
    assert qn == pytest.approx(B**3 * G / (12 * 1000.0), rel=1e-9)
