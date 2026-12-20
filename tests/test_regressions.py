"""Regression tests for continuum mechanics, constitutive models, asymptotics, plotting, and pure-NumPy isolation."""

from __future__ import annotations

import subprocess
import sys
import types

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import rheoconst
from rheoconst import convected as cv
from rheoconst import deformation as df
from rheoconst import differential as dm
from rheoconst import elastic as el
from rheoconst import equilibrium as eq
from rheoconst import (
    gnf,
    lve,
)
from rheoconst import kbkz as kb
from rheoconst import kinematics as kn
from rheoconst import lodge as lg
from rheoconst import matfunc as mf
from rheoconst import phenomena as ph
from rheoconst import plastic as pl_mod
from rheoconst import plotting as pl
from rheoconst import reference as ref
from rheoconst import spectra as sp
from rheoconst import stress as st
from rheoconst import thermal as th


def test_package_lazy_submodules_pure_numpy_isolation_and_exports():
    assert rheoconst.__version__ == "1.2.1"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['scipy'] = None; sys.modules['matplotlib'] = None; "
                "import rheoconst; "
                "assert rheoconst.__version__ == '1.2.1'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    assert rheoconst.plotting is pl
    assert rheoconst.reference is ref
    with pytest.raises(AttributeError):
        _ = rheoconst.nonexistent_submodule
    for name in rheoconst.__all__:
        assert hasattr(rheoconst, name)
    for mod in (getattr(rheoconst, n) for n in rheoconst.__all__ if isinstance(getattr(rheoconst, n), types.ModuleType)):
        for name in mod.__all__:
            assert callable(getattr(mod, name)), name
            assert getattr(mod, name).__doc__, f"{mod.__name__}.{name} has no docstring"


def test_parts1_and_2_hydrostatic_near_identity_and_domain_regressions():
    # C1: principal_stresses free of p^3 hydrostatic cancellation at 1 atm and 100 MPa
    for p_hyd in (1e5, 1e8):
        T = -p_hyd * np.eye(3) + np.diag([-1.0, 0.0, 1.0])
        assert st.principal_stresses(T) + p_hyd == pytest.approx([-1.0, 0.0, 1.0], abs=1e-12)

    # C2: jacobi_eigh deviatoric convergence & hencky_strain near identity and extreme stretch
    F_tiny = df.simple_shear(1e-14)
    H_tiny = df.hencky_strain(F_tiny)
    assert H_tiny[0, 1] == pytest.approx(5e-15, rel=1e-12)
    H_small = df.hencky_strain(df.simple_shear(1e-10))
    assert H_small[0, 0] == pytest.approx(2.5e-21, rel=1e-5)
    assert H_small[1, 1] == pytest.approx(-2.5e-21, rel=1e-5)
    F_ext = df.rotation(0.4) @ np.diag([1e9, 1e-9, 1.0])
    H_ext = df.hencky_strain(F_ext)
    assert np.all(np.isfinite(H_ext)) and np.trace(H_ext) == pytest.approx(0.0, abs=1e-6)

    # C3: shear_principal_stretches for negative shear gamma < 0 and gamma = 0
    lp, lm, chi = df.shear_principal_stretches(-2.0)
    assert lp > lm and lp == pytest.approx(np.sqrt(2.0) + 1.0)
    assert chi == pytest.approx(-np.pi / 8.0)
    assert df.shear_principal_stretches(0.0) == pytest.approx((1.0, 1.0, 0.25 * np.pi))

    # H2: Higham-scaled polar_decomposition at extreme stretch
    R_hi, U_hi, V_hi, hist_hi = df.polar_decomposition(df.rotation(0.35) @ df.equibiaxial(1e8))
    assert R_hi.T @ R_hi == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(R_hi) == pytest.approx(1.0, abs=1e-12)
    assert len(hist_hi) <= 20

    # H3, H4, H5 & domain validations across stress, deformation, elastic, equilibrium, kinematics
    T_rec = st.stress_from_tractions([10.0, 2.0, 0.0], [2.0, -5.0, 1.0], [0.0, 1.0, 3.0])
    assert T_rec.shape == (3, 3) and st.traction(T_rec, [1.0, 0.0, 0.0]) == pytest.approx([10.0, 2.0, 0.0])
    assert st.characteristic_roots(6.0, 11.0, 6.0) == pytest.approx([1.0, 2.0, 3.0])
    assert st.rod_plane_stress([10.0, 20.0], 0.0)[0] == pytest.approx([10.0, 20.0])
    assert st.traction(np.diag([1.0, 2.0, 3.0]), np.eye(3)) == pytest.approx(np.diag([1.0, 2.0, 3.0]))
    tn, ts = st.normal_shear(np.diag([1.0, 2.0, 3.0]), np.eye(3))
    assert tn == pytest.approx([1.0, 2.0, 3.0]) and ts == pytest.approx(0.0)

    # Batch (1, 3) shape preservation vs 1D (3,) scalar return
    assert isinstance(df.stretch(np.eye(3), [1.0, 0.0, 0.0]), float)
    assert df.stretch(np.eye(3), [[1.0, 0.0, 0.0]]).shape == (1,)
    assert df.area_ratio(np.eye(3), [[0.0, 1.0, 0.0]]).shape == (1,)
    assert kn.stretch_rate(kn.uniaxial(2.0), [[1.0, 0.0, 0.0]]).shape == (1,)
    w_mr, w1_mr, w2_mr = el.mooney_rivlin(3.5, np.array([3.5, 4.0]), 0.15, 0.05)
    assert w_mr.shape == w1_mr.shape == w2_mr.shape == (2,)
    assert isinstance(eq.torsion_radial_stress(1.0, 0.05, 5.0, lambda i1, i2: el.neo_hookean(i1, i2, 0.4)), float)

    # Underflow-safe & reversed-bracket equilibrium.bisect
    assert eq.bisect(lambda x: x - 1.25, 3.0, 0.0) == pytest.approx(1.25)
    with pytest.raises(ValueError):
        eq.bisect(lambda _x: -1e-200, 0.0, 2.0)
    with pytest.raises(ValueError):
        eq.bisect(lambda _x: np.nan, 0.0, 2.0)

    for bad_call in (
        lambda: st.traction(np.eye(3), [0.0, 0.0, 0.0]),
        lambda: st.invariants(np.eye(4)),
        lambda: st.mohr_extremes(np.eye(3)),
        lambda: st.plane_rotation(np.eye(3), -1, 0.2),
        lambda: st.rotate(np.eye(3), np.ones((2, 3))),
        lambda: st.stress_from_tractions([1, 2], [3, 4], [5, 6]),
        lambda: df.uniaxial(True),
        lambda: df.uniaxial(np.nan),
        lambda: df.rotation(0.2, axis=-1),
        lambda: df.torsion_gradient([1.0, 0.0, 0.0], 0.5, lam=-1.0),
        lambda: df.invariants(np.eye(2)),
        lambda: df.stretch(np.eye(3), [0.0, 0.0, 0.0]),
        lambda: el.gent(3.5, 3.5, 1.0, Jm=-5.0),
        lambda: el.extra_stress(np.diag([2.0, 1.0, 1.0]), lambda i1, i2: el.neo_hookean(i1, i2, 1.0)),
        lambda: el.fit_mooney_rivlin([1.0, 1.5, 2.0], [0.0, 1.0, 2.0]),
        lambda: el.ogden_energy([1.2, 0.9, 1.0 / 1.08], [1.0], [2.0, 3.0]),
        lambda: eq.tube_outer_radius(15.0, 30.0, 20.0),
        lambda: kn.expm(np.full((3, 3), np.inf)),
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_gnf_plastic_and_thermal_zero_rate_near_yield_and_overflow_regressions():
    # C4: gnf.stress_tensor at rest (D = 0) with steep power-law
    T_rest = gnf.stress_tensor(np.zeros((3, 3)), lambda g: gnf.power_law(g, 1e12, 0.01), p=100.0)
    assert T_rest == pytest.approx(-100.0 * np.eye(3))
    assert np.isinf(gnf.power_law(0.0, 10.0, 0.5))
    assert gnf.ellis_viscosity(100.0, 1000.0, 1.0, 200.0) == 0.0

    # C5: dynamic bracket expansion in gnf.rate_from_stress
    visc_cross = lambda g: gnf.cross(g, 45000.0, 0.0, 2.5, 0.4)
    assert gnf.rate_from_stress(1e-10, visc_cross) == pytest.approx(1e-10 / 45000.0, rel=1e-10)
    assert gnf.rate_from_stress(5000.0, lambda g: gnf.power_law(g, 10.0, 0.2)) == pytest.approx(500.0**5, rel=1e-10)
    assert gnf.tube_flow_rate(0.0, 1e-3, lambda t: t / 10.0) == 0.0
    assert gnf.slit_flow_rate(0.0, 2e-3, lambda t: t / 10.0) == 0.0
    assert gnf.tube_velocity(0.0, 100.0, 1e-3, lambda t: t / 10.0)[0] == pytest.approx(5e-3)

    # C6: gnf.cross_flow_slit for shear-thickening V = 0 (even/odd Gauss orders) and V < 0
    assert gnf.cross_flow_slit(0.0, 0.0, 2e-3, 10.0, 1.5) == (0.0, 0.0)
    q_odd, _ = gnf.cross_flow_slit(1e5, 0.0, 2e-3, 10.0, 1.5, order=81)
    assert np.isfinite(q_odd) and q_odd > 0.0
    qp, tdp = gnf.cross_flow_slit(5e7, 1e-2, 2e-3, 25981.0, 0.4)
    qn, tdn = gnf.cross_flow_slit(5e7, -1e-2, 2e-3, 25981.0, 0.4)
    assert qn == pytest.approx(qp, rel=1e-12) and tdn == pytest.approx(-tdp, rel=1e-12)

    # C7, H1, H6: viscoplastic zero-flow, near-yield Buckingham-Reiner positivity, Casson, extension_parameter
    assert pl_mod.plug_radius(0.0, 20.0, 0.01) == pytest.approx(0.01)
    assert pl_mod.plug_radius(np.array([0.0, 10.0, 40.0]), 20.0, 0.01) == pytest.approx([0.01, 0.01, 0.005])
    assert pl_mod.tube_velocity_bingham(0.005, 0.0, 0.01, 20.0, 0.5) == 0.0
    assert pl_mod.tube_herschel_bulkley(0.0, 0.01, 20.0, 5.0, 0.5) == 0.0
    assert pl_mod.buckingham_reiner(0.0, 0.01, 20.0, 0.5) == 0.0
    assert pl_mod.buckingham_reiner(-10.0, 0.01, 20.0, 0.5) == 0.0
    # Near-yield quadratic onset Q ~ pi R^3 tau_y eps^2 / (2 eta_p) down to eps = 1e-12 without cancellation
    eps = 1e-11
    q_ny = pl_mod.buckingham_reiner(20.0 * (1.0 + eps), 0.01, 20.0, 0.5)
    assert q_ny > 0.0 and q_ny == pytest.approx(np.pi * 0.01**3 * 20.0 * eps**2 / (2.0 * 0.5), rel=1e-9)
    assert pl_mod.casson_rate(-5.0, 20.0, 0.2) == 0.0
    r_st = np.linspace(1.0, 50.0, 20)
    assert pl_mod.fit_casson(r_st, r_st**1.5)[0] == 0.0
    assert pl_mod.extension_parameter(kn.uniaxial(2.0)) == pytest.approx(1.0)
    assert pl_mod.extension_parameter(kn.equibiaxial(2.0)) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        pl_mod.extension_parameter(np.eye(3))
    with pytest.raises(ValueError):
        pl_mod.biviscous_stress(1.0, 10.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        pl_mod.sag_thickness(10.0, 1000.0, 9.81, angle=0.0)

    # H7 & untested thermal helpers (couette_parameter, couette_theta_max)
    assert th.couette_parameter(8.0 * np.sinh(0.5) ** 2) == pytest.approx(1.0)
    assert th.couette_theta_max(8.0) == pytest.approx(np.log(2.0))
    th0, u0 = th.couette_exact(0.5, 0.0)
    assert isinstance(th0, float) and isinstance(u0, float) and th0 == 0.0 and u0 == 0.5
    lam_c, na_c = th.critical_stress_parameter()
    a_half = 0.5 * th.couette_parameter(na_c)
    assert a_half * np.tanh(a_half) == pytest.approx(1.0, abs=1e-14)
    assert lam_c == pytest.approx(3.5138307191251606, rel=1e-13)
    for bad_th in (
        lambda: th.viscosity_arrhenius(-10.0, 100.0, 5e4, 300.0),
        lambda: th.arrhenius_coefficient(5e4, 0.0),
        lambda: th.wlf_change_reference(17.44, 51.6, -60.0),
        lambda: th.couette_parameter(-0.1),
        lambda: th.couette_theta_max(-0.1),
    ):
        with pytest.raises(ValueError):
            bad_th()


def test_parts3_and_4_viscoelastic_asymptotics_and_stability_regressions():
    G_ldpe = np.array([1.29e5, 9.48e4, 5.86e4, 2.67e4, 9.80e3, 1.89e3, 1.80e2, 1.21e0])
    LAM_ldpe = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3])
    eta0_ldpe = lve.zero_shear_viscosity(G_ldpe, LAM_ldpe)

    # C8 & C9 (kbkz C1/C2): low-rate shear, slow rigid rotation frame indifference, 45-deg rotated planar extension, high-rate shear, large Hencky strain
    k_wag = kb.kernel_wagner()
    eta_lo, psi1_lo, psi2_lo = kb.shear_material_functions(1e-8, G_ldpe, LAM_ldpe, k_wag)
    assert eta_lo == pytest.approx(eta0_ldpe, rel=1e-5)
    assert psi1_lo == pytest.approx(ph.psi1_zero(G_ldpe, LAM_ldpe), rel=1e-4)
    assert psi2_lo == 0.0
    assert kb.shear_material_functions(0.0, G_ldpe, LAM_ldpe, k_wag)[0] == pytest.approx(eta0_ldpe)

    # Pure rigid-body rotation produces zero deviatoric stress even at omega = 0.99e-4, t = 1e4
    s_rot = kb.startup_stress(1e4, kn.rotation(0.99e-4), G_ldpe, LAM_ldpe, k_wag)
    assert s_rot - np.diag(np.diag(s_rot)) == pytest.approx(np.zeros((3, 3)), abs=1e-10)
    assert s_rot[0, 0] - s_rot[2, 2] == pytest.approx(0.0, abs=1e-10)

    # 45-deg rotated planar extension matches axis-aligned planar extension at Hencky strain eps = 10
    k_wd = kb.kernel_wagner_demarmels(0.14, -0.22)
    s_pl = kb.startup_stress(10.0, kn.planar(1.0), G_ldpe, LAM_ldpe, k_wd)
    s_mx = kb.startup_stress(10.0, kn.mixed(1.0, 1.0), G_ldpe, LAM_ldpe, k_wd)
    q45 = df.rotation(0.25 * np.pi)
    assert q45 @ s_pl @ q45.T == pytest.approx(s_mx, rel=1e-9, abs=1e-6)

    # High-rate steady shear (1e4 s^-1) and large Hencky strain (t * rate = 400) never crash or overflow to NaN
    mf_hi = kb.shear_material_functions(1e4, G_ldpe, LAM_ldpe, k_wag)
    assert np.all(np.isfinite(mf_hi)) and mf_hi[0] > 0.0
    eta_e_400 = ph.uniaxial_startup(400.0, 1.0, G_ldpe, LAM_ldpe)
    s_u_400 = kb.startup_stress(400.0, kn.uniaxial(1.0), G_ldpe, LAM_ldpe, k_wag)
    assert np.isfinite(eta_e_400) and np.all(np.isfinite(s_u_400))
    assert (s_u_400[0, 0] - s_u_400[1, 1]) == pytest.approx(eta_e_400, rel=1e-4)

    # C10 (matfunc C3): zero-weight & tiny-weight modes in retardation_spectrum and constrained_recoil
    jg0, j0, tau0, fl0 = mf.retardation_spectrum([0.0, 100.0], [0.1, 1.0])
    assert jg0 == pytest.approx(0.01) and j0.size == 0 and tau0.size == 0 and fl0 == pytest.approx(0.01)
    jg_t, j_t, _, _ = mf.retardation_spectrum([1e-30, 1e5], [1.0, 10.0])
    assert jg_t + j_t.sum() == pytest.approx(1e-5, rel=1e-12)
    rec0 = lg.constrained_recoil([0.0, 1.0], 2.0, [0.0, 100.0], [0.1, 1.5])
    assert rec0 == pytest.approx([3.0, 3.0])

    # C11 & M3 (spectra C4): descending frequency sweeps, rank-deficient NNLS, signed L-curve corner
    w_asc = np.logspace(-3, 3, 25)
    gp_s, gpp_s = mf.dynamic_moduli(w_asc, [200.0, 50.0], [0.1, 2.0])
    lam_grid = np.logspace(-3, 2, 12)
    g_asc, r_asc, p_asc = sp.fit_regularised(w_asc, gp_s, gpp_s, lam_grid, 0.05)
    g_desc, r_desc, p_desc = sp.fit_regularised(w_asc[::-1], gp_s[::-1], gpp_s[::-1], lam_grid, 0.05)
    assert g_desc == pytest.approx(g_asc, rel=1e-12) and r_desc == pytest.approx(r_asc) and p_desc == pytest.approx(p_desc)
    x_nnls = sp.nnls(np.array([[1.0, 0.0], [0.0, 1e-20]]), np.array([2.0, 1e20]))
    assert np.all(np.isfinite(x_nnls)) and x_nnls[0] == pytest.approx(2.0)

    # H2 (matfunc): single crossover when grid hits w = 1/lam exactly
    xc = mf.crossover_frequencies([100.0], [1.0])
    assert xc.shape == (1,) and xc[0] == pytest.approx(1.0)

    # H3, M1, M2 (convected & lodge): UCM supercritical NaN, array rate startup, cancellation-free small-rate extension, stiff multi-mode RK4
    assert np.all(np.isnan(cv.ucm_steady_stress(kn.uniaxial(1.0), 1000.0, 1.0)))
    assert np.all(np.isnan(cv.ucm_steady_stress(kn.uniaxial(0.5), 1000.0, 1.0)))
    u_arr = cv.ucm_startup_uniaxial(1.0, np.array([-1.0, 0.0, 0.5]), 1000.0, 1.0)
    assert u_arr.shape == (3,) and u_arr[1] == pytest.approx(3000.0 * (-np.expm1(-1.0)))
    eps_u = 2.0**-40
    assert cv.ucm_startup_uniaxial(1.0 / eps_u, 0.5 * (1.0 - eps_u), 1.0, 1.0) == pytest.approx(2.0 * (-np.expm1(-1.0)) / eps_u, rel=1e-10)
    d1_tiny, d2_tiny = lg.startup_extension(2.0, 1e-16, [100.0], [1.0])
    assert d1_tiny == pytest.approx(300.0 * 1e-16 * (-np.expm1(-2.0)), rel=1e-12) and d2_tiny == 0.0
    se_arr, _ = lg.steady_extension(np.array([0.05, 0.1, 0.15]), [100.0, 50.0, 20.0], [0.2, 0.5, 1.0])
    assert se_arr.shape == (3,) and se_arr[0] == pytest.approx(lg.steady_extension(0.05, [100.0, 50.0, 20.0], [0.2, 0.5, 1.0])[0])
    stiff_tau = cv.integrate_stress(dm.giesekus(0.3), kn.shear(1.0), np.linspace(0.0, 0.5, 51), G_ldpe * LAM_ldpe, LAM_ldpe)
    assert np.all(np.isfinite(stiff_tau)) and stiff_tau[-1, 0, 1] > 0.0

    # H4 & H5: Giesekus alpha = 0, alpha = 1, rate = 0; high-frequency omega = 1e160; zero-frequency rules
    assert dm.giesekus_shear_exact(1.0, 1000.0, 1.0, 0.0) == pytest.approx((1000.0, 2000.0, 0.0))
    assert dm.giesekus_shear_exact(1.0, 1000.0, 1.0, 1.0) == pytest.approx((500.0, 1000.0, -500.0))
    assert dm.giesekus_shear_exact(0.0, 1000.0, 1.0, 0.3) == pytest.approx((1000.0, 2000.0, -300.0))
    assert dm.giesekus_uniaxial_exact(0.2, 1000.0, 1.0, 0.0) == pytest.approx(cv.ucm_steady_uniaxial(0.2, 1000.0, 1.0))
    assert dm.steady_extension(dm.giesekus(1.0), 2.0, 1000.0, 1.0) == pytest.approx(2500.0, rel=1e-6)
    assert dm.steady_shear(dm.giesekus(0.3), 0.0, 1000.0, 1.0) == pytest.approx((1000.0, 2000.0, -300.0), rel=1e-5)
    assert dm.steady_extension(dm.giesekus(0.3), 0.0, 1000.0, 1.0) == pytest.approx(3000.0)
    assert dm.step_shear_damping(dm.phan_thien_tanner(0.1, 0.1), 0.0) == pytest.approx(1.0)

    gp_inf, gpp_inf = mf.dynamic_moduli(1e160, G_ldpe, LAM_ldpe)
    assert gp_inf == pytest.approx(G_ldpe.sum()) and gpp_inf == pytest.approx(np.sum(G_ldpe / (1e160 * LAM_ldpe)), rel=1e-12)
    assert mf.complex_viscosity(0.0, G_ldpe, LAM_ldpe) == pytest.approx((eta0_ldpe, 0.0, eta0_ldpe))
    assert ph.cox_merz(0.0, G_ldpe, LAM_ldpe) == pytest.approx(eta0_ldpe)
    assert ph.gleissle_mirror(0.0, G_ldpe, LAM_ldpe) == pytest.approx(eta0_ldpe)
    assert ph.laun_rule(0.0, G_ldpe, LAM_ldpe) == pytest.approx(ph.psi1_zero(G_ldpe, LAM_ldpe))
    eta_huge, psi_huge = ph.startup_shear(1e150, 1.0, G_ldpe, LAM_ldpe)
    eta_st, psi_st = ph.steady_shear(1.0, G_ldpe, LAM_ldpe)
    assert eta_huge == pytest.approx(eta_st) and psi_huge == pytest.approx(psi_st)
    assert np.all(np.isfinite(sp.modulus_residuals(np.array([5.0, 400.0]), np.array([1.0, 10.0]), np.array([100.0, 120.0]), np.array([10.0, 5.0]))[1]))
    assert lg.oldroyd_b_moduli(1e160, 0.0, 100.0, 1.0) == pytest.approx((100.0, 100.0 / 1e160))
    assert ref.factorable_shear_quad(0.0, 1.0, [100.0], [1.0], lambda _g: 1.0) == (0.0, 0.0)


def test_plotting_style_colormaps_panel_labels_and_slope_triangle():
    matplotlib.use("Agg", force=False)
    pl.use_style()
    assert plt.rcParams["figure.dpi"] == 180
    assert "josey2024" in matplotlib.colormaps and "josey2024_r" in matplotlib.colormaps

    fig, axs = pl.figure(2, 2)
    assert axs.shape == (2, 2)
    t_tl = pl.panel_label(axs[0, 0], "(a)", x=0.05, y=0.92)
    t_br = pl.panel_label(axs[0, 1], "(b)", x=0.95, y=0.08)
    assert t_tl.get_ha() == "left" and t_tl.get_va() == "top"
    assert t_br.get_ha() == "right" and t_br.get_va() == "bottom"

    axs[1, 0].set_xscale("log")
    axs[1, 0].set_yscale("log")
    pl.slope_triangle(axs[1, 0], 1.0, 1.0, 2.0, width_decades=0.5, above=False)
    pl.slope_triangle(axs[1, 0], 1.0, 1.0, -1.5, width_decades=0.5, above=True, label=r"$-3/2$")
    with pytest.raises(ValueError):
        pl.slope_triangle(axs[1, 0], 0.0, 1.0, 2.0)
    plt.close(fig)

    with pytest.raises(ValueError):
        pl.figure(1, 3)
    with pytest.raises(ValueError):
        pl.figure(True, 1)
    with pytest.raises(ValueError):
        pl.palette(0)
    with pytest.raises(ValueError):
        pl.palette(True)
    assert len(pl.palette(5)) == 5
    assert len(pl.palette(9)) == 9


def test_v120_continuum_viscous_and_thermal_asymptotic_precision():
    # Hydrostatic pressure invariance of shear traction in stress.normal_shear
    T_gpa = -1.0e9 * np.eye(3) + np.array([[0.0, 2.5, 0.0], [2.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    tn, ts = st.normal_shear(T_gpa, [1.0, 0.0, 0.0])
    assert tn == pytest.approx(-1.0e9, rel=1e-14)
    assert ts == pytest.approx(2.5, rel=1e-13)

    # 2x2-minor second invariant free of I1^2 - tr(A^2) diagonal cancellation
    assert df.invariants(df.finger(df.uniaxial(1.0e6)))[1] == pytest.approx(2.0e6, rel=1e-11)
    assert st.invariants(np.diag([1.0e10, 1.0e-7, 0.0]))[1] == pytest.approx(1000.0, rel=1e-12)

    # Scale-invariant normals, right-handed Jacobi basis, and Nanson area_ratio across 240 decades
    _, vecs_rh, _ = st.jacobi_eigh(np.diag([2.0, 1.0, 3.0]))
    assert np.linalg.det(vecs_rh) == pytest.approx(1.0, abs=1e-14)
    for scale in (1.0e-200, 1.0e200):
        assert st.jacobi_eigh(scale * np.array([[1.0, 2.0, 0.0], [2.0, 3.0, 0.0], [0.0, 0.0, 1.0]]))[0] / scale == pytest.approx(
            [2.0 - np.sqrt(5.0), 1.0, 2.0 + np.sqrt(5.0)], rel=1e-13
        )
    assert df.area_ratio(1.0e120 * np.eye(3), [1.0, 0.0, 0.0]) == pytest.approx(1.0e240, rel=1e-13)
    assert df.area_ratio(1.0e-120 * np.eye(3), [1.0, 0.0, 0.0]) == pytest.approx(1.0e-240, rel=1e-13)

    # Rotated extreme-stretch hyperelastic extra_stress & cancellation-free thick-tube inflation
    Q_rot = df.rotation(0.61)
    tau_rot = el.extra_stress(Q_rot @ df.uniaxial(1.0e6), lambda i1, i2: el.mooney_rivlin(i1, i2, 0.15, 0.05))
    assert np.all(np.isfinite(tau_rot))
    nh_unit = lambda i1, i2: el.neo_hookean(i1, i2, 1.0)
    assert eq.tube_pressure_thick(1.0e5, 1.0e-4, 2.0e-4, nh_unit) == pytest.approx(np.log(2.0), rel=1e-12)
    assert eq.tube_pressure_thick_neo_hookean(1.0 + 1.0e-9, 1.0, 1.0 + 1.0e-9, 1.0) == pytest.approx(4.0e-18, rel=1e-7)

    # Signed slit_power_law, overflow-proof Carreau-Yasuda inversion, near-yield Bingham velocity, and 0-ULP Couette wall BCs
    qp_s, gwp_s = gnf.slit_power_law(120.0, 2.0e-3, 10.0, 0.4)
    qn_s, gwn_s = gnf.slit_power_law(-120.0, 2.0e-3, 10.0, 0.4)
    assert qn_s == pytest.approx(-qp_s, rel=1e-14) and gwn_s == pytest.approx(-gwp_s, rel=1e-14)
    cy_sharp = lambda g: gnf.carreau_yasuda(g, 1.0, 0.0, 10.0, 0.1, a=10.0)
    r_inv = gnf.rate_from_stress(500.0, cy_sharp)
    assert r_inv * cy_sharp(r_inv) == pytest.approx(500.0, rel=1e-10)
    eps_y = 1.0e-11
    tw_ny = 20.0 * (1.0 + eps_y)
    assert pl_mod.tube_velocity_bingham(0.0, tw_ny, 0.01, 20.0, 0.5) == pytest.approx(
        0.01 * (tw_ny - 20.0) ** 2 / (2.0 * 0.5 * tw_ny), rel=1e-9
    )
    th_tiny, _ = th.couette_exact([0.0, 0.5, 1.0], 1.0e-16)
    assert th_tiny[0] == 0.0 and th_tiny[2] == 0.0 and th_tiny[1] == pytest.approx(1.25e-17, rel=1e-12)


def test_v120_viscoelastic_asymptotics_nnls_and_stiff_rk4():
    G_ldpe = np.array([1.29e5, 9.48e4, 5.86e4, 2.67e4, 9.80e3, 1.89e3, 1.80e2, 1.21e0])
    LAM_ldpe = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3])

    # C1 & C5: Doi-Edwards & PSM large-stretch plateau preservation + high-rate shear_material_functions
    s_de_300 = kb.startup_stress(300.0, kn.uniaxial(1.0), [100.0], [1.0e4], kb.kernel_doi_edwards())
    s_de_400 = kb.startup_stress(400.0, kn.uniaxial(1.0), [100.0], [1.0e4], kb.kernel_doi_edwards())
    assert s_de_400[0, 0] - s_de_400[1, 1] == pytest.approx(s_de_300[0, 0] - s_de_300[1, 1], rel=1e-4)
    assert s_de_400[0, 0] - s_de_400[1, 1] == pytest.approx(500.0, rel=5e-4)
    eta_kb_hi, _ = kb.shear_material_functions(1.0e14, G_ldpe, LAM_ldpe, kb.kernel_wagner())[:2]
    eta_ph_hi, _ = ph.steady_shear(1.0e14, G_ldpe, LAM_ldpe)
    assert eta_kb_hi == pytest.approx(eta_ph_hi, rel=1e-4)

    # C2: phenomena.uniaxial_startup at alpha = 0, alpha = 1 (compression), and tiny rate -> 3 * eta^+(t)
    assert ph.uniaxial_startup(200.0, 1.0, [100.0], [1000.0], alpha=0.0) == pytest.approx(
        ph.uniaxial_startup(100.0, 1.0, [100.0], [1000.0], alpha=0.0), rel=1e-8
    )
    assert ph.uniaxial_startup(200.0, -1.0, [100.0], [1000.0], alpha=1.0) == pytest.approx(
        ph.uniaxial_startup(100.0, -1.0, [100.0], [1000.0], alpha=1.0), rel=1e-8
    )
    assert ph.uniaxial_startup(1.0, 1.0e-16, G_ldpe, LAM_ldpe) == pytest.approx(
        ph.uniaxial_startup(1.0, 0.0, G_ldpe, LAM_ldpe), rel=1e-11
    )

    # C3 & C6: Stiff nonlinear stress relaxation in convected.integrate_stress & exact step_shear_damping == 1 for exp-PTT (xi = 0)
    tau0_stiff = np.diag([24.0, -0.8, -0.8]) * 1000.0
    for mdl in (dm.giesekus(0.5), dm.phan_thien_tanner(0.5, xi=0.0, exponential=True)):
        rel_hist = cv.integrate_stress(mdl, np.zeros((3, 3)), [0.0, 0.5, 1.0], 1000.0, 1.0, tau0=tau0_stiff)
        assert np.all(np.isfinite(rel_hist))
        for snap in rel_hist:
            assert np.min(np.linalg.eigvalsh(np.eye(3) + snap / 1000.0)) > 0.0
    wm_hist = cv.integrate_stress(dm.white_metzner(5.0), kn.shear(10.0), np.linspace(0.0, 2.0, 11), 1000.0, 1.0)
    assert np.all(np.isfinite(wm_hist)) and wm_hist[-1, 0, 1] > 0.0
    assert dm.step_shear_damping(dm.phan_thien_tanner(0.3, xi=0.0, exponential=True), [2.0, 10.0, 18.0]) == pytest.approx(
        [1.0, 1.0, 1.0], rel=1e-9
    )

    # C4: Scale-invariant & KKT-exact spectra.nnls
    assert sp.nnls(np.eye(2), np.array([1.0e-14, 2.0e-14])) == pytest.approx([1.0e-14, 2.0e-14], rel=1e-12)
    A_kkt = np.array([[2.0, 1.9], [0.0, 0.1]]) * 1.0e12
    b_kkt = np.array([1.0, 0.2])
    x_kkt = sp.nnls(A_kkt, b_kkt)
    assert x_kkt[0] == 0.0 and x_kkt[1] == pytest.approx((1.9 * 1.0 + 0.1 * 0.2) / ((1.9**2 + 0.1**2) * 1.0e12), rel=1e-11)

    # C7, C8, C9: small-step creep_by_stepping & stress_maxwell_modes, wide-spectrum retardation_spectrum, long-time constrained_recoil
    assert lve.stress_maxwell_modes([0.0, 1.0e-5], [0.0, 1.0e-3], [1.0e6], [1.0e12])[1] == pytest.approx(1000.0, rel=1e-12)
    assert mf.creep_by_stepping([0.0, 1.0e-14], [1.0, 1.0], [100.0], [1.0e3])[1] == pytest.approx(0.01, rel=1e-10)
    jg_w, j_w, _, _ = mf.retardation_spectrum([1.0e160, 1.0], [1.0e-160, 1.0])
    assert jg_w + j_w.sum() == pytest.approx(0.25, rel=1e-12)
    rec_long = lg.constrained_recoil([1.0e6, 1.0e16, 1.0e20], 0.1, G_ldpe, LAM_ldpe)
    assert rec_long[1] == pytest.approx(rec_long[0], rel=1e-11) and rec_long[2] == pytest.approx(rec_long[0], rel=1e-11)


def test_falsifiability_signed_parity_frame_rotation_scale_and_grid_convergence():
    # 1. Signed & zero-rate parity across viscometric and viscoelastic models
    for mdl in (
        dm.ucm(),
        dm.giesekus(0.3),
        dm.phan_thien_tanner(0.2, xi=0.1, exponential=True),
        dm.larson(0.25),
        dm.white_metzner(0.4),
        dm.johnson_segalman(0.2),
    ):
        tp = dm.steady_stress(mdl, kn.shear(2.0), 500.0, 0.8)
        tn = dm.steady_stress(mdl, kn.shear(-2.0), 500.0, 0.8)
        t0 = dm.steady_stress(mdl, kn.shear(0.0), 500.0, 0.8)
        assert tn[0, 1] == pytest.approx(-tp[0, 1], rel=1e-11)
        assert (tn[0, 0] - tn[1, 1]) == pytest.approx(tp[0, 0] - tp[1, 1], rel=1e-11)
        assert t0 == pytest.approx(np.zeros((3, 3)), abs=1e-12)
        assert dm.steady_shear(mdl, 0.0, 500.0, 0.8)[0] == pytest.approx(500.0, rel=1e-9)

    # 2. 3D oblique frame-rotation invariance (37 deg about x3 followed by 29 deg about x1)
    Q = df.rotation(np.deg2rad(29.0), axis=0) @ df.rotation(np.deg2rad(37.0), axis=2)
    L_base = kn.mixed(0.35, 0.8)
    L_rot = Q @ L_base @ Q.T
    for mdl in (dm.ucm(), dm.giesekus(0.3), dm.phan_thien_tanner(0.15, xi=0.05)):
        tau_b = dm.steady_stress(mdl, L_base, 800.0, 0.5)
        tau_r = dm.steady_stress(mdl, L_rot, 800.0, 0.5)
        assert tau_r == pytest.approx(Q @ tau_b @ Q.T, rel=1e-10, abs=1e-8)

    # 3. 10^+-12 unit-scale invariance
    for scale in (1.0e-12, 1.0e12):
        assert mf.crossover_frequencies([scale * 100.0], [1.25]) == pytest.approx([0.8], rel=1e-10)
        tau_sc = dm.steady_stress(dm.giesekus(0.3), kn.shear(1.5), scale * 1000.0, 1.0)
        tau_ref = dm.steady_stress(dm.giesekus(0.3), kn.shear(1.5), 1000.0, 1.0)
        assert tau_sc / scale == pytest.approx(tau_ref, rel=1e-11)

    # 4. 3-level grid convergence (N, 2N, 4N) on Lodge memory integral (trapezoidal O(h^2)) and det(F) == 1 conservation
    errs = []
    tau_ucm_ref = cv.integrate_stress(dm.ucm(), kn.shear(1.2), np.linspace(0.0, 1.0, 401), 400.0, 0.8)[-1, 0, 1]
    for n_pts in (26, 51, 101):
        tg = np.linspace(0.0, 1.0, n_pts)
        Fg = lg.deformation_history(kn.shear(1.2), tg)
        assert np.linalg.det(Fg[-1]) == pytest.approx(1.0, abs=1e-12)
        errs.append(abs(lg.lodge_stress(tg, Fg, [500.0], [0.8])[-1, 0, 1] - tau_ucm_ref))
    assert np.log2(errs[0] / errs[1]) > 1.9 and np.log2(errs[1] / errs[2]) > 1.9


def test_v1_2_1_extreme_stretch_small_time_n1_and_validation_regressions():
    # A-H1: kbkz._strain_measure_steady free of inf * 0 -> NaN at large extensional stretch (2 * rate * t > 300)
    s_lodge = kb.startup_stress(5.0, kn.uniaxial(100.0), [100.0], [1.0], kb.kernel_lodge())
    assert not np.any(np.isnan(s_lodge))
    s_rot_lodge = kb.startup_stress(5.0, kn.mixed(100.0, 100.0), [100.0], [1.0], kb.kernel_lodge())
    assert not np.any(np.isnan(s_rot_lodge))

    # A-H2: small-t/lam N1 quadratic growth without cancellation and without lam**2 overflow
    assert cv.ucm_startup_shear(1e-10, 2.0, 1000.0, 1.0)[1] == pytest.approx(1000.0 * 4.0 * 1e-20, rel=1e-12)
    assert lg.startup_shear(1e-10, 2.0, [1000.0], [1.0])[1] == pytest.approx(1000.0 * 4.0 * 1e-20, rel=1e-12)
    assert cv.ucm_startup_shear(1.0, 1.0, 1e200, 1e200)[1] == pytest.approx(1.0, rel=1e-12)

    # A-M3 & A-L1: extreme Wi >= 1e155, ||L|| >= 1e155, and near-unity stretch lam = 1 + 1e-15
    assert np.all(np.isfinite(dm.giesekus_shear_exact(1e160, 1000.0, 1.0, 0.3)))
    assert dm.giesekus_uniaxial_exact(1e160, 1000.0, 1.0, 0.3) == pytest.approx(2000.0 / 0.3)
    assert dm.johnson_segalman_shear_exact(1e160, 1000.0, 1.0, 0.2) == (0.0, 0.0, 0.0)
    assert np.isinf(kn.dissipation(kn.shear(1e160), 1.0))
    assert np.isinf(st.invariants(np.eye(3) * 1e120)[2])
    assert np.isinf(df.invariants(np.eye(3) * 1e120)[2])
    t_nh, _ = el.uniaxial(1.0 + 1e-15, lambda i1, i2: el.neo_hookean(i1, i2, 1.0))
    assert t_nh == pytest.approx(3e-15, rel=1e-12)

    # A-M4 & A-M5: validation guards in convected, kbkz.strain_measure, gnf.wall_shear_rate_tube, phenomena
    for bad in (
        lambda: cv.upper_convected(np.ones((3, 3), dtype=bool), np.zeros((3, 3))),
        lambda: cv.ucm_rate(np.zeros((3, 3)), np.zeros((3, 3)), -1.0, 1.0),
        lambda: kb.strain_measure(np.full((3, 3), np.nan), kb.kernel_lodge()),
        lambda: kb.strain_measure(np.ones((3, 3), dtype=bool), kb.kernel_lodge()),
        lambda: gnf.wall_shear_rate_tube([1.0, 2.0], [10.0, 10.0], 1e-3),
        lambda: ph.weissenberg_number(1.0, [0.0], [1.0]),
        lambda: ph.overshoot(1.0, [0.0], [1.0]),
    ):
        with pytest.raises(ValueError):
            bad()
