"""Chapter 14: the Lodge rubber-like liquid."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import convected as cv
from rheoconst import kinematics as kn
from rheoconst import lodge as lg
from rheoconst import lve
from rheoconst import matfunc as mf

GC, LAMC = np.array([1000.0, 300.0]), np.array([1.0, 0.1])
LAM8 = np.array([1.0e3, 1.0e2, 1.0e1, 1.0, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4])
G8 = np.array([1.00, 1.80e2, 1.89e3, 9.80e3, 2.67e4, 5.86e4, 9.48e4, 1.29e5])


def L_unsteady(tt):
    return kn.mixed(1.0 + 0.5 * np.sin(2.0 * tt), 0.3) + 0.2 * np.cos(tt) * kn.uniaxial(1.0)


def test_relative_finger_and_strain_histories():
    F_now, F_past = kn.deformation_gradient(kn.shear(1.0), 2.0), kn.deformation_gradient(kn.shear(1.0), 0.5)
    B = lg.relative_finger(F_now, F_past)
    assert B[0, 1] == pytest.approx(1.5) and B[0, 0] == pytest.approx(1 + 1.5**2) and B[1, 1] == pytest.approx(1.0)
    assert lg.relative_finger(F_now, F_now) == pytest.approx(np.eye(3))
    tp = np.array([-1.0, 0.0, 0.5, 2.0])
    assert lg.shear_strain_history(tp, 2.0, "step", 0.5) == pytest.approx([0.5, 0.5, 0.0, 0.0])
    assert lg.shear_strain_history(tp, 2.0, "startup", 1.0) == pytest.approx([2.0, 2.0, 1.5, 0.0])
    with pytest.raises(ValueError):
        lg.shear_strain_history(tp, 2.0, "ramp", 1.0)


def test_deformation_history_against_matrix_exponential():
    t = np.linspace(0.0, 1.5, 151)
    F = lg.deformation_history(kn.mixed(1.0, 0.3), t)
    assert F[-1] == pytest.approx(kn.deformation_gradient(kn.mixed(1.0, 0.3), 1.5), abs=1e-9)
    assert np.linalg.det(lg.deformation_history(L_unsteady, t)[-1]) == pytest.approx(1.0, abs=1e-8)


def test_memory_integral_equals_ucm_modes():
    ref_ucm = cv.integrate_stress(cv.ucm_rate, L_unsteady, np.linspace(0.0, 2.0, 2001), GC * LAMC, LAMC)[-1] + GC.sum() * np.eye(3)
    errs = []
    for n in (100, 200):
        tt = np.linspace(0.0, 2.0, n + 1)
        s = lg.lodge_stress(tt, lg.deformation_history(L_unsteady, tt), GC, LAMC)[-1]
        errs.append(np.abs(s - ref_ucm).max() / np.abs(ref_ucm).max())
    assert errs[1] < 2e-4 and errs[0] / errs[1] == pytest.approx(4.0, rel=0.1)


def test_shear_closed_forms():
    tt = np.linspace(0.0, 4.0, 801)
    s = lg.lodge_stress(tt, lg.deformation_history(kn.shear(2.0), tt), GC, LAMC)
    a, b = lg.startup_shear(tt, 2.0, GC, LAMC)
    assert s[:, 0, 1] == pytest.approx(a, abs=1e-5 * a.max()) and s[:, 0, 0] - s[:, 1, 1] == pytest.approx(b, abs=1e-5 * b.max())
    assert s[:, 1, 1] == pytest.approx(s[:, 2, 2])
    u12, un1 = cv.ucm_startup_shear(1.3, 2.0, 1000.0, 1.0)
    l12, ln1 = lg.startup_shear(1.3, 2.0, [1000.0], [1.0])
    assert (float(l12), float(ln1)) == pytest.approx((float(u12), float(un1)))
    tau, n1 = lg.step_shear(np.array([0.1, 3.0]), 5.0, GC, LAMC)
    assert tau == pytest.approx(5.0 * lve.relaxation_modulus(np.array([0.1, 3.0]), GC, LAMC)) and n1 / tau == pytest.approx(5.0)


def test_extension_closed_forms():
    tt = np.linspace(0.0, 4.0, 801)
    for m in (-0.5, 1.0, 0.0):
        s = lg.lodge_stress(tt, lg.deformation_history(np.diag([0.3, 0.3 * m, -0.3 * (1 + m)]), tt), GC, LAMC)
        d1, d2 = lg.startup_extension(tt, 0.3, GC, LAMC, m)
        assert s[:, 0, 0] - s[:, 2, 2] == pytest.approx(d1, abs=1e-5 * d1.max())
        assert s[:, 1, 1] - s[:, 2, 2] == pytest.approx(d2, abs=1e-5 * d1.max())
    d1, d2 = lg.steady_extension(0.3, [1000.0], [1.0])
    assert d1 / 0.3 == pytest.approx(float(cv.ucm_steady_uniaxial(0.3, 1000.0, 1.0))) and d2 == pytest.approx(0.0)
    assert lg.startup_extension(200.0, 0.3, [1000.0], [1.0])[0] == pytest.approx(d1, rel=1e-9)
    assert np.isnan(lg.steady_extension(0.6, [1000.0], [1.0])[0])
    assert float(lg.startup_extension(1.5, 2.0, [1000.0], [1.0])[0]) == pytest.approx(float(cv.ucm_startup_uniaxial(1.5, 2.0, 1000.0, 1.0)) * 2.0)
    assert float(lg.startup_extension(3.0, 0.5, [1000.0], [1.0])[0]) == pytest.approx(1000.0 * (3.0 + 1.0) - 1000.0 * ((1 - np.exp(-4.5)) / 1.5 + np.exp(-4.5)))


def test_sudden_deformation_is_neo_hookean():
    fast = 1.0e5
    tf = np.linspace(0.0, 2.0 / fast, 101)
    Ff = lg.deformation_history(kn.mixed(fast, 0.5), tf)
    sf = lg.lodge_stress(tf, Ff, GC, LAMC)[-1]
    assert sf == pytest.approx(GC.sum() * Ff[-1] @ Ff[-1].T, rel=1e-3, abs=1e-3 * np.abs(sf).max())
    rest = lg.lodge_stress(np.linspace(0.0, 1.0, 2001), np.tile(np.eye(3), (2001, 1, 1)), GC, LAMC)[-1]
    assert rest == pytest.approx(GC.sum() * np.eye(3), rel=1e-4, abs=1e-9)


def test_constrained_recoil():
    tr = np.array([0.0, 0.01, 1.0, 100.0, 1.0e4, 1.0e6])
    rec = lg.constrained_recoil(tr, 0.1, G8, LAM8)
    tau_s, n1_s = lg.startup_shear(1.0e7, 0.1, G8, LAM8)
    assert rec == pytest.approx(float(tau_s) * mf.recoverable_compliance(tr, G8, LAM8), rel=1e-6)
    assert rec[-1] == pytest.approx(float(n1_s / (2 * tau_s)), rel=1e-6)
    assert rec[0] == pytest.approx(lve.zero_shear_viscosity(G8, LAM8) * 0.1 / G8.sum())
    assert lg.constrained_recoil(np.array([0.0, 5.0]), 2.0, [1000.0], [1.0]) == pytest.approx([2.0, 2.0])
    assert np.all(np.diff(lg.constrained_recoil(np.logspace(-4, 5, 50), 0.1, G8, LAM8)) >= 0)


def test_oldroyd_b_and_energy():
    t12, n1 = lg.oldroyd_b_shear(2.0, 2.2, 0.23, 0.27)
    assert (float(t12), float(n1)) == pytest.approx((4.86, 2 * 0.23 * 0.27 * 4.0))
    gp, gpp = lg.oldroyd_b_moduli(0.01, 2.2, 0.23, 0.27)
    assert 2 * float(gp) == pytest.approx(float(lg.oldroyd_b_shear(0.01, 2.2, 0.23, 0.27)[1]), rel=1e-4)
    assert float(gpp) / 0.01 == pytest.approx(2.43, rel=1e-4)
    te = np.linspace(0.0, 2.0, 4001)
    tau = cv.integrate_stress(cv.ucm_rate, L_unsteady, te, 1000.0, 1.0)
    power = np.array([np.sum(tau[i] * kn.rate_of_deformation(L_unsteady(te[i]))) for i in range(te.size)])
    stored = lg.stored_energy(tau + 1000.0 * np.eye(3), 1000.0)
    work = np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(te))
    lost = np.sum(0.5 * (stored[1:] + stored[:-1]) * np.diff(te))
    assert work == pytest.approx(stored[-1] + lost, rel=1e-6)
    steady = cv.ucm_steady_stress(kn.shear(2.0), 1000.0, 1.0)
    assert float(lg.stored_energy(steady + 1000.0 * np.eye(3), 1000.0)) == pytest.approx(0.5 * 8000.0)
