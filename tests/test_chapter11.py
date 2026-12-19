"""Chapter 11: fitting a discrete relaxation spectrum."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rheoconst import lve
from rheoconst import matfunc as mf
from rheoconst import reference as ref
from rheoconst import spectra as sp

LAM5 = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
G5 = np.array([2.0e5, 1.0e5, 1.0e4, 1.0e2, 10.0])


@pytest.fixture(scope="module")
def data():
    G_true, lam_true = lve.spectrum_to_modes(lambda x: 500.0 * (x / 100.0) ** (-0.4) * np.exp(-x / 100.0), 1e-7, 1e5, 12)
    omega = np.logspace(-2, 2, 21)
    Gp, Gpp = sp.synthetic_moduli(omega, G_true, lam_true, 0.03, np.random.default_rng(11))
    return G_true, lam_true, omega, Gp, Gpp


def test_true_material_constants(data):
    G_true, lam_true = data[:2]
    eta = 500.0 * 100.0 * math.gamma(0.6)
    assert lve.zero_shear_viscosity(G_true, lam_true) == pytest.approx(eta, rel=1e-4)
    assert lve.steady_state_compliance(G_true, lam_true) == pytest.approx(500.0 * 100.0**2 * math.gamma(1.6) / eta**2, rel=1e-4)


def test_kernel_and_exact_linear_recovery():
    w = np.logspace(-3, 3, 31)
    a, b = mf.dynamic_moduli(w, G5, LAM5)
    assert sp.kernel_matrix(w, LAM5) @ G5 == pytest.approx(np.concatenate([a, b]))
    assert sp.fit_linear(w, a, b, LAM5) == pytest.approx(G5, rel=1e-10)
    assert sp.fit_nonnegative(w, a, b, LAM5) == pytest.approx(G5, rel=1e-10)
    assert sp.relative_rms(w, a, b, G5, LAM5) == pytest.approx(0.0, abs=1e-14)
    with pytest.raises(ValueError):
        sp.relative_system(w, -a, b, LAM5)


def test_nonlinear_recovery_and_library(data):
    w = np.logspace(-3, 3, 31)
    a, b = mf.dynamic_moduli(w, G5, LAM5)
    Gf, lf, rms, _ = sp.fit_nonlinear(w, a, b, G5 * np.array([2, 0.5, 2, 0.5, 2]), LAM5 * np.array([0.5, 2, 0.6, 1.7, 0.5]))
    assert rms < 1e-12 and lf == pytest.approx(LAM5, rel=1e-9) and Gf == pytest.approx(G5, rel=1e-9)
    _, _, omega, Gp, Gpp = data
    lam_i = np.logspace(-2.5, 2.5, 5)
    g_i = sp.fit_nonnegative(omega, Gp, Gpp, lam_i) + 1.0
    Gn, ln_, rms, _ = sp.fit_nonlinear(omega, Gp, Gpp, g_i, lam_i)
    Gs, ls, rms_s = ref.nonlinear_fit_scipy(omega, Gp, Gpp, g_i, lam_i)
    assert rms == pytest.approx(rms_s, rel=1e-6) and rms == pytest.approx(0.0331, abs=2e-4)
    assert ln_ == pytest.approx(ls, rel=1e-5)


def test_jacobian_against_finite_differences(data):
    _, _, omega, Gp, Gpp = data
    p0 = np.concatenate([np.log([1e5, 1e4, 1e3]), np.log([0.01, 1.0, 50.0])])
    _, J0 = sp.modulus_residuals(p0, omega, Gp, Gpp)
    h = 1e-5
    Jn = np.column_stack([(sp.modulus_residuals(p0 + h * e, omega, Gp, Gpp)[0] - sp.modulus_residuals(p0 - h * e, omega, Gp, Gpp)[0]) / (2 * h) for e in np.eye(6)])
    assert Jn == pytest.approx(J0, abs=1e-8)


def test_nnls_against_library_and_optimality(data):
    _, _, omega, Gp, Gpp = data
    A, b = sp.relative_system(omega, Gp, Gpp, np.logspace(-3, 3, 25))
    x = sp.nnls(A, b)
    assert np.all(x >= 0) and (x == 0).sum() >= 8
    assert x == pytest.approx(ref.nnls_scipy(A, b), rel=1e-8, abs=1e-8 * x.max())
    grad = A.T @ (A @ x - b)
    assert np.abs(grad[x > 0]).max() < 1e-10 and grad[x == 0].min() > -1e-10
    rng = np.random.default_rng(3)
    M = rng.standard_normal((30, 8))
    y = rng.standard_normal(30)
    assert sp.nnls(M, y) == pytest.approx(ref.nnls_scipy(M, y), abs=1e-10)


def test_ill_conditioning_and_nonuniqueness(data):
    G_true, lam_true, omega, Gp, Gpp = data
    c1, c4 = (sp.condition_number(omega, Gp, Gpp, np.logspace(-3, 3, 6 * k + 1)) for k in (1, 4))
    assert c1 < 20 and c4 > 1e5
    g4 = sp.fit_linear(omega, Gp, Gpp, np.logspace(-3, 3, 25))
    assert (g4 < 0).sum() >= 8
    gA = sp.fit_linear(omega, Gp, Gpp, np.logspace(-3, 3, 7))
    gB = sp.fit_linear(omega, Gp, Gpp, np.logspace(-2.5, 2.5, 6))
    rA, rB = sp.relative_rms(omega, Gp, Gpp, gA, np.logspace(-3, 3, 7)), sp.relative_rms(omega, Gp, Gpp, gB, np.logspace(-2.5, 2.5, 6))
    assert rA == pytest.approx(0.0391, abs=2e-4) and rB == pytest.approx(0.0433, abs=2e-4)
    assert np.sum(gB * np.logspace(-2.5, 2.5, 6)) / lve.zero_shear_viscosity(G_true, lam_true) == pytest.approx(1.153, abs=2e-3)


def test_regularisation_improves_on_plain_fit(data):
    G_true, lam_true, omega, Gp, Gpp = data
    lam_r = np.logspace(-3, 3, 25)
    exact = mf.dynamic_moduli(omega, G_true, lam_true)
    plain = sp.relative_rms(omega, exact[0], exact[1], sp.fit_linear(omega, Gp, Gpp, lam_r), lam_r)
    g, res, pen = sp.fit_regularised(omega, Gp, Gpp, lam_r, 0.178, nonnegative=False)
    assert sp.relative_rms(omega, exact[0], exact[1], g, lam_r) < 0.6 * plain
    alphas = np.logspace(-6, 3, 19)
    r, p = sp.l_curve(omega, Gp, Gpp, lam_r, alphas, nonnegative=False)
    assert np.all(np.diff(r) > 0) and np.all(np.diff(p) < 0)
    assert 0 < sp.l_curve_corner(r, p) < alphas.size - 1
    assert sp.second_difference(5) @ np.arange(5.0) == pytest.approx(0.0)
    gn, _, _ = sp.fit_regularised(omega, Gp, Gpp, lam_r, 10.0)
    assert np.all(gn >= 0)


def test_noise_statistics(data):
    G_true, lam_true, omega, _, _ = data
    rng = np.random.default_rng(5)
    lam13 = np.logspace(-3, 3, 13)
    vals = []
    for _ in range(120):
        d1, d2 = sp.synthetic_moduli(omega, G_true, lam_true, 0.03, rng)
        vals.append(sp.relative_rms(omega, d1, d2, sp.fit_linear(omega, d1, d2, lam13), lam13))
    assert np.sqrt(np.mean(np.square(vals))) == pytest.approx(0.03 * np.sqrt(1 - 13 / 42), rel=0.05)
