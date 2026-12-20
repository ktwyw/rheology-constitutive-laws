"""Energy balance in viscous flow: temperature- and pressure-dependent viscosity and viscous heating (Chapter 8).

Plane Couette flow between isothermal plates with the viscosity ``eta0 exp(-b (T - T0))`` has a closed solution
in terms of the Nahme-Griffith number ``Na = b eta0 v0^2 / k``.  Dimensionless variables: ``xi = y/B``,
``theta = b (T - T0)``, ``u = v/v0``.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_real_array, as_real_float

__all__ = [
    "viscosity_exponential",
    "viscosity_arrhenius",
    "arrhenius_coefficient",
    "wlf_log_shift",
    "wlf_change_reference",
    "brinkman_number",
    "nahme_number",
    "couette_constant_viscosity",
    "couette_parameter",
    "couette_exact",
    "couette_stress_ratio",
    "couette_theta_max",
    "stress_parameter",
    "critical_stress_parameter",
    "adiabatic_rise",
    "barus_inlet_pressure",
]

GAS_CONSTANT = 8.314462618  # J/(mol K)


def viscosity_exponential(T, eta_r: float, b: float, T_r: float):
    """Viscosity ``eta_r exp(-b (T - T_r))``."""
    T_arr = as_real_array(T, "T")
    eta_r_val = as_real_float(eta_r, "eta_r", positive=True)
    b_val = as_real_float(b, "b")
    T_r_val = as_real_float(T_r, "T_r")
    out = (eta_r_val * np.exp(-b_val * (T_arr - T_r_val))) + 0.0
    return float(out) + 0.0 if np.ndim(T) == 0 else out


def viscosity_arrhenius(T, eta_r: float, E: float, T_r: float):
    """Arrhenius viscosity ``eta_r exp[(E/R)(1/T - 1/T_r)]`` with activation energy ``E`` (J/mol) and ``T`` (K)."""
    T_arr = as_real_array(T, "T", positive=True)
    eta_r_val = as_real_float(eta_r, "eta_r", positive=True)
    E_val = as_real_float(E, "E")
    T_r_val = as_real_float(T_r, "T_r", positive=True)
    out = (eta_r_val * np.exp(E_val / GAS_CONSTANT * (1.0 / T_arr - 1.0 / T_r_val))) + 0.0
    return float(out) + 0.0 if np.ndim(T) == 0 else out


def arrhenius_coefficient(E: float, T: float) -> float:
    """Local temperature coefficient ``b = -d ln(eta)/dT = E/(R T^2)`` of an Arrhenius viscosity (``T`` in K)."""
    E_val = as_real_float(E, "E")
    T_val = as_real_float(T, "T", positive=True)
    return float(E_val / (GAS_CONSTANT * T_val**2)) + 0.0


def wlf_log_shift(T, C1: float, C2: float, T_r: float):
    """WLF shift ``log10(eta(T)/eta(T_r)) = -C1 (T - T_r)/(C2 + T - T_r)``."""
    T_arr = as_real_array(T, "T")
    C1_val = as_real_float(C1, "C1")
    C2_val = as_real_float(C2, "C2", positive=True)
    T_r_val = as_real_float(T_r, "T_r")
    dT = T_arr - T_r_val
    if np.any(C2_val + dT <= 0.0):
        raise ValueError("the WLF equation is singular at T = T_r - C2")
    out = (-C1_val * dT / (C2_val + dT)) + 0.0
    return float(out) + 0.0 if np.ndim(T) == 0 else out


def wlf_change_reference(C1: float, C2: float, dT: float) -> tuple[float, float]:
    """WLF constants for a reference temperature higher by ``dT``: ``C2' = C2 + dT``, ``C1' = C1 C2/C2'``."""
    C1_val = as_real_float(C1, "C1")
    C2_val = as_real_float(C2, "C2", positive=True)
    dT_val = as_real_float(dT, "dT")
    C2n = C2_val + dT_val
    if C2n <= 0.0:
        raise ValueError("new reference temperature must lie above the WLF singularity T_r - C2")
    return float(C1_val * C2_val / C2n) + 0.0, float(C2n) + 0.0


def brinkman_number(eta: float, v0, k: float, dT: float):
    """Brinkman number ``eta v0^2/(k dT)``: heat generated versus heat conducted for temperature difference ``dT``."""
    eta_val = as_real_float(eta, "eta", non_negative=True)
    v0_arr = as_real_array(v0, "v0")
    k_val = as_real_float(k, "k", positive=True)
    dT_val = as_real_float(dT, "dT", positive=True)
    out = (eta_val * v0_arr**2 / (k_val * dT_val)) + 0.0
    return float(out) + 0.0 if np.ndim(v0) == 0 else out


def nahme_number(b: float, eta0: float, v0, k: float):
    """Nahme-Griffith number ``b eta0 v0^2/k``: dissipative temperature rise versus viscosity-changing rise ``1/b``."""
    b_val = as_real_float(b, "b", non_negative=True)
    eta0_val = as_real_float(eta0, "eta0", non_negative=True)
    v0_arr = as_real_array(v0, "v0")
    k_val = as_real_float(k, "k", positive=True)
    out = (b_val * eta0_val * v0_arr**2 / k_val) + 0.0
    return float(out) + 0.0 if np.ndim(v0) == 0 else out


def couette_constant_viscosity(xi, eta: float, v0: float, k: float):
    """Temperature rise ``T - T0 = (eta v0^2/2k) xi (1 - xi)`` in plane Couette flow with constant viscosity."""
    xi_arr = as_real_array(xi, "xi")
    if np.any((xi_arr < 0.0) | (xi_arr > 1.0)):
        raise ValueError("xi must lie in [0, 1]")
    eta_val = as_real_float(eta, "eta", non_negative=True)
    v0_val = as_real_float(v0, "v0")
    k_val = as_real_float(k, "k", positive=True)
    out = (eta_val * v0_val**2 / (2.0 * k_val) * xi_arr * (1.0 - xi_arr)) + 0.0
    return float(out) + 0.0 if np.ndim(xi) == 0 else out


def couette_parameter(Na):
    """The parameter ``a = 2 arcsinh(sqrt(Na/8))`` of the exact solution."""
    na_arr = as_real_array(Na, "Na", non_negative=True)
    out = (2.0 * np.arcsinh(np.sqrt(na_arr / 8.0))) + 0.0
    return float(out) + 0.0 if np.ndim(Na) == 0 else out


def couette_exact(xi, Na: float):
    """Exact plane Couette flow with exponential viscosity: returns ``(theta, u)`` at the positions ``xi``.

    ``theta = ln(1 + Na/8) - 2 ln cosh(a (xi - 1/2))`` and ``u = [1 + tanh(a (xi - 1/2))/tanh(a/2)]/2``.
    """
    Na_val = as_real_float(Na, "Na", non_negative=True)
    scalar = np.ndim(xi) == 0
    xi_arr = as_real_array(xi, "xi")
    if np.any((xi_arr < 0.0) | (xi_arr > 1.0)):
        raise ValueError("xi must lie in [0, 1]")
    if Na_val == 0.0:
        if scalar:
            return 0.0, float(xi_arr) + 0.0
        return np.zeros_like(xi_arr), xi_arr.copy() + 0.0
    a = float(couette_parameter(Na_val))
    half_z = a * (xi_arr - 0.5)
    ch = np.cosh(half_z)
    theta = np.log1p((np.sinh(a * xi_arr) / ch) * (np.sinh(a * (1.0 - xi_arr)) / ch)) + 0.0
    u = (0.5 * (1.0 + np.tanh(half_z) / np.tanh(0.5 * a))) + 0.0
    if scalar:
        return float(theta) + 0.0, float(u) + 0.0
    return theta, u


def couette_stress_ratio(Na):
    """Shear stress divided by its isothermal value ``eta0 v0/B``: ``a/sinh(a)``."""
    a = np.asarray(couette_parameter(Na), dtype=float)
    small = a < 1e-4
    big = a > 700.0
    mid_a = np.where(small | big, 1.0, a)
    out = np.where(
        small,
        1.0 - a**2 / 6.0 + 7.0 * a**4 / 360.0,
        np.where(big, 2.0 * a * np.exp(-a), a / np.sinh(mid_a)),
    )
    out = out + 0.0
    return float(out) + 0.0 if np.ndim(Na) == 0 else out


def couette_theta_max(Na):
    """Largest dimensionless temperature rise, at the mid-plane: ``ln(1 + Na/8)``."""
    na_arr = as_real_array(Na, "Na", non_negative=True)
    out = np.log1p(na_arr / 8.0) + 0.0
    return float(out) + 0.0 if np.ndim(Na) == 0 else out


def stress_parameter(Na):
    """Dimensionless squared stress ``lambda = b tau^2 B^2/(k eta0) = Na (a/sinh a)^2`` reached at the number ``Na``."""
    a = np.asarray(couette_parameter(Na), dtype=float)
    out = (((np.sqrt(2.0) * a) / np.cosh(0.5 * a)) ** 2) + 0.0
    return float(out) + 0.0 if np.ndim(Na) == 0 else out


def critical_stress_parameter() -> tuple[float, float]:
    """Largest ``lambda`` for which a steady state exists, and the Nahme-Griffith number at which it is reached.

    The maximum of ``lambda = 2 a^2/cosh^2(a/2)`` is where ``(a/2) tanh(a/2) = 1`` (solved by bisection).
    """
    lo, hi = 1.0, 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid * np.tanh(mid) < 1.0:
            lo = mid
        else:
            hi = mid
    h = 0.5 * (lo + hi)  # h = a/2
    return float(8.0 * h**2 / np.cosh(h) ** 2) + 0.0, float(8.0 * np.sinh(h) ** 2) + 0.0


def adiabatic_rise(t, b: float, eta0: float, rate: float, rho_c: float):
    """Temperature rise without heat loss at a fixed shear rate: ``(1/b) ln(1 + b eta0 rate^2 t/(rho c))``."""
    t_arr = as_real_array(t, "t", non_negative=True)
    b_val = as_real_float(b, "b", non_negative=True)
    eta0_val = as_real_float(eta0, "eta0", non_negative=True)
    rate_val = as_real_float(rate, "rate")
    rho_c_val = as_real_float(rho_c, "rho_c", positive=True)
    q = eta0_val * rate_val**2 * t_arr / rho_c_val
    if b_val == 0.0:
        out = q + 0.0
    else:
        out = (np.log1p(b_val * q) / b_val) + 0.0
    return float(out) + 0.0 if np.ndim(t) == 0 else out


def barus_inlet_pressure(dp0, a_p: float):
    """Inlet pressure of tube flow with the viscosity ``eta0 exp(a_p p)``: ``-ln(1 - a_p dp0)/a_p``.

    ``dp0`` is the pressure drop that the same flow rate would need with the viscosity ``eta0`` everywhere; the
    outlet is at zero pressure.  No steady flow exists for ``a_p dp0 >= 1``.
    """
    dp0_arr = as_real_array(dp0, "dp0")
    a_p_val = as_real_float(a_p, "a_p")
    if np.any(a_p_val * dp0_arr >= 1.0):
        raise ValueError("no steady flow: a_p * dp0 must be below 1")
    if a_p_val == 0.0:
        return float(dp0_arr) + 0.0 if np.ndim(dp0) == 0 else dp0_arr.copy() + 0.0
    out = (-np.log1p(-a_p_val * dp0_arr) / a_p_val) + 0.0
    return float(out) + 0.0 if np.ndim(dp0) == 0 else out
