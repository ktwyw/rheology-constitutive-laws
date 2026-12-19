"""Chapter 15: K-BKZ and factorable integral models."""

from __future__ import annotations

import numpy as np
import pytest

from rheoconst import kbkz as kb
from rheoconst import kinematics as kn
from rheoconst import lodge as lg
from rheoconst import lve
from rheoconst import phenomena as ph
from rheoconst import reference as ref

LAM = np.array([1.0e3, 1.0e2, 1.0e1, 1.0, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4])
G = np.array([1.00, 1.80e2, 1.89e3, 9.80e3, 2.67e4, 5.86e4, 9.48e4, 1.29e5])
KERNELS = {
    "two": kb.kernel_wagner(),
    "psm": kb.kernel_psm(0.0013, 0.068),
    "wd": kb.kernel_wagner_demarmels(0.11, -0.27),
    "de": kb.kernel_doi_edwards(),
    "lodge": kb.kernel_lodge(),
}


def test_linear_limit_and_shear_reduction():
    for k in KERNELS.values():
        p1, p2 = k(3.0, 3.0)
        assert float(p1 - p2) == pytest.approx(1.0)
    g = np.array([0.5, 2.0, 8.0])
    assert kb.shear_kernel(g, KERNELS["two"])[0] == pytest.approx(ph.damping(g))
    assert kb.shear_kernel(g, KERNELS["psm"])[0] == pytest.approx(1 / (1 + 0.0693 * g**2))
    h, r = kb.shear_kernel(g, KERNELS["wd"])
    assert h == pytest.approx(1 / (1 + 0.11 * g**2)) and r == pytest.approx(-0.27)
    assert kb.shear_kernel(1e-4, KERNELS["de"])[1] == pytest.approx(-2 / 7, abs=1e-6)


def test_lodge_meissner_for_all_kernels():
    F = np.eye(3)
    F[0, 1] = 3.0
    for k in KERNELS.values():
        s = kb.step_stress(np.array([0.1, 5.0]), F, G, LAM, k)
        assert (s[:, 0, 0] - s[:, 1, 1]) / s[:, 0, 1] == pytest.approx(3.0)
        assert s[0, 0, 1] / (3.0 * float(lve.relaxation_modulus(0.1, G, LAM))) == pytest.approx(float(kb.shear_kernel(3.0, k)[0]))


def test_startup_against_adaptive_quadrature():
    for name, Lf, tq in (("psm", kn.shear(1.0), 2.0), ("wd", kn.uniaxial(1.0), 2.0), ("de", kn.mixed(1.0, 0.3), 1.5)):
        a = kb.startup_stress(tq, Lf, G, LAM, KERNELS[name])
        b = ref.kernel_startup_quad(tq, Lf, G, LAM, KERNELS[name])
        assert a == pytest.approx(b, rel=1e-9, abs=1e-9 * np.abs(b).max())


def test_known_cases_lodge_and_two_exponentials():
    tq = np.array([0.3, 3.0])
    sl = kb.startup_stress(tq, kn.shear(2.0), G[3:5], LAM[3:5], KERNELS["lodge"])
    a, b = lg.startup_shear(tq, 2.0, G[3:5], LAM[3:5])
    assert sl[:, 0, 1] == pytest.approx(a, rel=1e-10) and sl[:, 0, 0] - sl[:, 1, 1] == pytest.approx(b, rel=1e-10)
    se = kb.startup_stress(tq, np.diag([0.3, 0.0, -0.3]), G[3:5], LAM[3:5], KERNELS["lodge"])
    d1, d2 = lg.startup_extension(tq, 0.3, G[3:5], LAM[3:5], 0.0)
    assert se[:, 0, 0] - se[:, 2, 2] == pytest.approx(d1, rel=1e-10) and se[:, 1, 1] - se[:, 2, 2] == pytest.approx(d2, rel=1e-10)
    m = kb.shear_material_functions(np.array([0.01, 1.0]), G, LAM, KERNELS["two"])
    e, p = ph.steady_shear(np.array([0.01, 1.0]), G, LAM)
    assert m[:, 0] == pytest.approx(e, rel=1e-6) and m[:, 1] == pytest.approx(p, rel=1e-8) and m[:, 2] == pytest.approx(0.0)
    su = kb.startup_stress(3.0, kn.uniaxial(1.0), G, LAM, KERNELS["two"])
    assert (su[0, 0] - su[1, 1]) == pytest.approx(ph.uniaxial_startup(3.0, 1.0, G, LAM), rel=1e-9)


def test_history_integral_and_matrix_exponential():
    back = np.concatenate([[0.0], np.logspace(-6, 0, 300)]) * 2.0
    th = (2.0 - back)[::-1]
    hist = kb.stress_history(th, lg.deformation_history(kn.shear(1.0), th), G, LAM, KERNELS["wd"])[-1]
    direct = kb.startup_stress(2.0, kn.shear(1.0), G, LAM, KERNELS["wd"])
    assert hist == pytest.approx(direct, rel=2e-3, abs=2e-3 * np.abs(direct).max())
    lodge_hist = kb.stress_history(th, lg.deformation_history(kn.shear(1.0), th), G, LAM, KERNELS["lodge"])[-1]
    assert lodge_hist == pytest.approx(lg.lodge_stress(th, lg.deformation_history(kn.shear(1.0), th), G, LAM)[-1])
    A = 3.0 * kn.mixed(1.0, 0.3) + 0.7 * kn.uniaxial(1.0)
    assert kb.matrix_exponential(A) == pytest.approx(ref.expm_scipy(A), rel=1e-12, abs=1e-12)
    assert kb.matrix_exponential(np.zeros((3, 3))) == pytest.approx(np.eye(3))


def test_potential_and_integrability():
    h = 1e-5
    k = KERNELS["de"]
    p1, p2 = k(5.0, 4.0)
    u1 = (kb.potential_doi_edwards(5.0 + h, 4.0) - kb.potential_doi_edwards(5.0 - h, 4.0)) / (2 * h)
    u2 = (kb.potential_doi_edwards(5.0, 4.0 + h) - kb.potential_doi_edwards(5.0, 4.0 - h)) / (2 * h)
    assert float(p1) == pytest.approx(2 * u1, abs=1e-8) and float(p2) == pytest.approx(-2 * u2, abs=1e-8)
    assert kb.potential_doi_edwards(3.0, 3.0) == pytest.approx(0.0)

    def defect(kern):
        d12 = (float(kern(5.0, 4.0 + h)[0]) - float(kern(5.0, 4.0 - h)[0])) / (2 * h)
        d21 = (float(kern(5.0 + h, 4.0)[1]) - float(kern(5.0 - h, 4.0)[1])) / (2 * h)
        return d12 + d21

    assert abs(defect(KERNELS["de"])) < 1e-8 and abs(defect(KERNELS["lodge"])) < 1e-12
    assert abs(defect(KERNELS["psm"])) > 1e-2 and abs(defect(KERNELS["wd"])) > 1e-2


def test_currie_against_orientation_average():
    for g in (0.1, 1.0, 3.0):
        F = np.eye(3)
        F[0, 1] = g
        Q = ref.doi_edwards_orientation(F, order=120)
        S = kb.strain_measure(F @ F.T, KERNELS["de"])
        assert S[0, 1] == pytest.approx(Q[0, 1], rel=0.03)
        assert (Q[0, 0] - Q[1, 1]) / Q[0, 1] == pytest.approx(g, rel=1e-4)
        assert (S[1, 1] - S[2, 2]) / (S[0, 0] - S[1, 1]) == pytest.approx((Q[1, 1] - Q[2, 2]) / (Q[0, 0] - Q[1, 1]), abs=0.005)
    F = np.diag([10.0, 10.0**-0.5, 10.0**-0.5])
    Q = ref.doi_edwards_orientation(F, order=160)
    assert 4.5 < Q[0, 0] - Q[1, 1] < 5.0


def test_damping_extraction_and_extension_trends():
    t = np.logspace(-1, 2, 13)
    G_lin = lve.relaxation_modulus(t, G, LAM)
    h, spread = kb.damping_from_step(ph.step_strain(t, 5.0, G, LAM)[0] / 5.0, G_lin)
    assert h == pytest.approx(float(ph.damping(5.0))) and spread == pytest.approx(0.0, abs=1e-12)
    g = np.linspace(0.5, 10.0, 20)
    assert kb.fit_damping(g, np.exp(-0.2 * g), "exponential") == pytest.approx(0.2)
    assert kb.fit_damping(g, 1 / (1 + 0.3 * g**2 / 3), "psm") == pytest.approx(0.3)
    with pytest.raises(ValueError):
        kb.fit_damping(g, g, "cubic")
    lin = float(lve.startup_viscosity(4.0, G, LAM))
    uni = kb.startup_stress(4.0, kn.uniaxial(1.0), G, LAM, KERNELS["psm"])
    bi = kb.startup_stress(4.0, kn.equibiaxial(1.0), G, LAM, KERNELS["psm"])
    de = kb.startup_stress(4.0, kn.uniaxial(1.0), G, LAM, KERNELS["de"])
    assert (uni[0, 0] - uni[2, 2]) / (3 * lin) == pytest.approx(9.678, abs=5e-3)
    assert (bi[0, 0] - bi[2, 2]) / (6 * lin) < 0.3 and (de[0, 0] - de[2, 2]) / (3 * lin) < 1.0
