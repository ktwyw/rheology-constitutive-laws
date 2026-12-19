"""Chapter 16: Maxwell-type differential models."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import convected as cv
from rheoconst import differential as dm
from rheoconst import kinematics as kn
from rheoconst import phenomena as ph
from rheoconst import reference as ref

ETA0, LAM1 = 1000.0, 1.0
LAM = np.array([1.0e3, 1.0e2, 1.0e1, 1.0, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4])
G = np.array([1.00, 1.80e2, 1.89e3, 9.80e3, 2.67e4, 5.86e4, 9.48e4, 1.29e5])
MODELS = {
    "ucm": dm.ucm(),
    "giesekus": dm.giesekus(0.3),
    "ptt": dm.phan_thien_tanner(0.1),
    "ptt_slip": dm.phan_thien_tanner(0.1, 0.1),
    "larson": dm.larson(0.35),
    "wm": dm.white_metzner(0.3),
    "js": dm.johnson_segalman(0.2),
}


def test_all_models_reduce_to_maxwell_at_small_stress():
    tau = 1e-5 * np.array([[2.0, 1.0, 0.3], [1.0, -1.0, 0.5], [0.3, 0.5, 0.7]]) * ETA0 / LAM1
    L = kn.mixed(0.7, 0.4)
    base = cv.ucm_rate(tau, L, ETA0, LAM1)
    assert MODELS["ucm"](tau, L, ETA0, LAM1) == pytest.approx(base, rel=1e-13)
    for m in MODELS.values():
        assert np.abs(m(tau, L, ETA0, LAM1) - base).max() < 1e-5 * np.abs(base).max()
    for name in ("giesekus", "ptt", "ptt_slip", "larson", "js"):
        s = dm.steady_shear(MODELS[name], 1e-3, ETA0, LAM1)
        assert s[0] == pytest.approx(ETA0, rel=1e-5) and s[1] == pytest.approx(2 * ETA0 * LAM1, rel=1e-5)


def test_steady_shear_against_closed_forms():
    w = np.logspace(-3, 4, 15)
    num = dm.steady_shear(MODELS["giesekus"], w, ETA0, LAM1)
    exact = np.array(dm.giesekus_shear_exact(w, ETA0, LAM1, 0.3)).T
    assert num == pytest.approx(exact, rel=1e-7)
    num = dm.steady_shear(MODELS["js"], w, ETA0, LAM1)
    exact = np.array(dm.johnson_segalman_shear_exact(w, ETA0, LAM1, 0.2)).T
    assert num == pytest.approx(exact, rel=1e-9)
    assert num[:, 2] / num[:, 1] == pytest.approx(-0.1)
    num = dm.steady_shear(MODELS["wm"], w, ETA0, LAM1)
    exact = np.array(dm.white_metzner_shear_exact(w, ETA0, LAM1, 0.3)).T
    assert num[:, :2] == pytest.approx(exact[:, :2], rel=1e-9) and np.abs(num[:, 2]).max() < 1e-9 * num[:, 1].max()
    low = dm.giesekus_shear_exact(1e-6, ETA0, LAM1, 0.3)                 # stable at very low rates
    assert low[0] == pytest.approx(ETA0) and low[2] / low[1] == pytest.approx(-0.15, rel=1e-6)


def test_second_normal_stress_ratios():
    assert dm.steady_shear(MODELS["ptt_slip"], 5.0, ETA0, LAM1)[2] / dm.steady_shear(MODELS["ptt_slip"], 5.0, ETA0, LAM1)[1] == pytest.approx(-0.05)
    for name in ("ptt", "larson", "wm", "ucm"):
        s = dm.steady_shear(MODELS[name], 5.0, ETA0, LAM1)
        assert abs(s[2]) < 1e-9 * s[1]
    plateau = 100.0 * dm.giesekus_shear_exact(100.0 / LAM1, ETA0, LAM1, 0.5)[0] / ETA0      # shear stress / G for alpha = 1/2
    assert plateau == pytest.approx(1.0, abs=6e-3)


def test_steady_extension_and_singularities():
    w = np.logspace(-2, 4, 13)
    assert dm.steady_extension(MODELS["giesekus"], w, ETA0, LAM1) == pytest.approx(dm.giesekus_uniaxial_exact(w, ETA0, LAM1, 0.3), rel=1e-9)
    assert float(dm.steady_extension(MODELS["giesekus"], 1e4, ETA0, LAM1)) / (3 * ETA0) == pytest.approx(2 / 0.9, rel=1e-3)
    assert float(dm.steady_extension(dm.phan_thien_tanner(0.1, exponential=False), 1e4, ETA0, LAM1)) / (3 * ETA0) == pytest.approx(2 / 0.3, rel=1e-3)
    assert float(dm.steady_extension(MODELS["ucm"], 0.3, ETA0, LAM1)) == pytest.approx(float(cv.ucm_steady_uniaxial(0.3, ETA0, LAM1)))
    for name, crit in (("ucm", 0.5), ("js", 1 / 1.6), ("wm", 1 / (2 - 3**0.5 * 0.3))):
        assert np.isfinite(dm.steady_extension(MODELS[name], 0.98 * crit, ETA0, LAM1))
        assert np.isnan(dm.steady_extension(MODELS[name], 1.02 * crit, ETA0, LAM1))
    e = dm.steady_extension(MODELS["ptt"], np.array([0.3, 1.0, 30.0]), ETA0, LAM1)
    assert e[1] > e[0] and e[1] > e[2]                                    # a maximum
    strong = dm.steady_extension(dm.phan_thien_tanner(0.01), np.array([1.0, 3.0]), ETA0, LAM1) / (3 * ETA0)
    assert np.all(np.isfinite(strong)) and strong.max() > 20.0            # adaptive continuation through the steep rise


def test_newton_against_library_root_and_time_integration():
    for name in ("ptt", "ptt_slip", "larson"):
        for L in (kn.shear(3.0), kn.uniaxial(0.8), kn.mixed(1.0, 0.3)):
            a = dm.steady_stress(MODELS[name], L, ETA0, LAM1)
            b = ref.steady_root_scipy(MODELS[name], L, ETA0, LAM1, guess=1.02 * a)
            assert a == pytest.approx(b, rel=1e-9, abs=1e-9 * ETA0)
    t = np.linspace(0.0, 2.0, 401)
    for name in ("giesekus", "larson", "js"):
        a = cv.integrate_stress(MODELS[name], kn.shear(10.0), t, ETA0, LAM1)
        b = ref.stress_ode(MODELS[name], kn.shear(10.0), t, ETA0, LAM1)
        assert np.abs(a - b).max() < 1e-7 * np.abs(b).max()
    end = cv.integrate_stress(MODELS["giesekus"], kn.shear(3.0), np.linspace(0.0, 30.0, 6001), ETA0, LAM1)[-1]
    assert end == pytest.approx(dm.steady_stress(MODELS["giesekus"], kn.shear(3.0), ETA0, LAM1), rel=1e-9, abs=1e-9 * ETA0)


def test_startup_features():
    t = np.linspace(0.0, 12.0, 2401)
    js = cv.integrate_stress(MODELS["js"], kn.shear(10.0), t, ETA0, LAM1)[:, 0, 1]
    assert js.min() < 0.0                                                  # negative shear stress during start-up
    gi = cv.integrate_stress(MODELS["giesekus"], kn.shear(10.0), t, ETA0, LAM1)[:, 0, 1]
    assert gi.max() > 1.5 * gi[-1] and 3.0 < t[np.argmax(gi)] * 10.0 < 5.0  # one overshoot at a strain of about 4
    wm = cv.integrate_stress(MODELS["wm"], kn.shear(10.0), t, ETA0, LAM1)[:, 0, 1]
    assert np.all(np.diff(wm) > -1e-9 * wm.max())                          # monotonic


def test_damping_functions_after_a_step():
    g = np.array([0.5, 2.0, 5.0, 10.0])
    assert dm.step_shear_damping(MODELS["larson"], g) == pytest.approx(1 / (1 + 0.35 * g**2 / 3), rel=1e-5)
    assert dm.step_shear_damping(MODELS["js"], g) == pytest.approx(np.sin(0.6 * g) / (0.6 * g), abs=1e-5)
    assert dm.step_shear_damping(MODELS["giesekus"], g) == pytest.approx(1.0, abs=1e-4)
    assert dm.step_shear_damping(MODELS["js"], 10.0) < 0.0
    assert isinstance(dm.step_shear_damping(MODELS["ucm"], 2.0), float)


def test_spectrum_of_modes():
    rates = np.logspace(-3, 2, 6)
    s = dm.steady_shear(dm.giesekus(0.3), rates, G * LAM, LAM)
    closed = sum(np.array(dm.giesekus_shear_exact(rates, g * la, la, 0.3)) for g, la in zip(G, LAM)).T
    assert s == pytest.approx(closed, rel=1e-8)
    eta_int = ph.steady_shear(rates, G, LAM)[0]
    assert np.abs(s[:, 0] / eta_int - 1).max() < 0.15                      # Section 16.5
    lar = dm.steady_shear(dm.larson(0.35), rates, G * LAM, LAM)[:, 0]
    assert np.abs(lar / eta_int - 1).max() < 0.08
    assert float(dm.steady_extension(dm.giesekus(0.3), 1e-4, G * LAM, LAM)) == pytest.approx(3 * (G * LAM).sum(), rel=1e-2)
    assert np.all(dm.steady_stress(dm.giesekus(0.3), np.zeros((3, 3)), ETA0, LAM1) == 0.0)
