"""Energy balance in viscous flow: temperature- and pressure-dependent viscosity and viscous heating (Chapter 8).

Plane Couette flow between isothermal plates with the viscosity ``eta0 exp(-b (T - T0))`` has a closed solution
in terms of the Nahme-Griffith number ``Na = b eta0 v0^2 / k``.  Dimensionless variables: ``xi = y/B``,
``theta = b (T - T0)``, ``u = v/v0``.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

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
    return eta_r * np.exp(-b * (np.asarray(T, float) - T_r))


def viscosity_arrhenius(T, eta_r: float, E: float, T_r: float):
    """Arrhenius viscosity ``eta_r exp[(E/R)(1/T - 1/T_r)]`` with the activation energy ``E`` in J/mol and ``T`` in K."""
    T_arr = np.asarray(T, float)
    if T_r <= 0.0 or np.any(T_arr <= 0.0):
        raise ValueError("Arrhenius temperatures T and T_r must be positive (in K)")
    out = eta_r * np.exp(E / GAS_CONSTANT * (1.0 / T_arr - 1.0 / T_r))
    return float(out) if np.ndim(T) == 0 else out


def arrhenius_coefficient(E: float, T: float) -> float:
    """Local temperature coefficient ``b = -d ln(eta)/dT = E/(R T^2)`` of an Arrhenius viscosity (``T`` in K)."""
    if T <= 0.0:
        raise ValueError("temperature T must be positive (in K)")
    return float(E / (GAS_CONSTANT * T**2))


def wlf_log_shift(T, C1: float, C2: float, T_r: float):
    """WLF shift ``log10(eta(T)/eta(T_r)) = -C1 (T - T_r)/(C2 + T - T_r)``."""
    dT = np.asarray(T, float) - T_r
    if np.any(C2 + dT <= 0):
        raise ValueError("the WLF equation is singular at T = T_r - C2")
    return -C1 * dT / (C2 + dT)


def wlf_change_reference(C1: float, C2: float, dT: float) -> tuple[float, float]:
    """WLF constants for a reference temperature higher by ``dT``: ``C2' = C2 + dT``, ``C1' = C1 C2/C2'``."""
    C2n = C2 + dT
    if C2n <= 0.0:
        raise ValueError("new reference temperature must lie above the WLF singularity T_r - C2")
    return float(C1 * C2 / C2n), float(C2n)


def brinkman_number(eta: float, v0: float, k: float, dT: float) -> float:
    """Brinkman number ``eta v0^2/(k dT)``: heat generated against heat conducted for a temperature difference ``dT``."""
    return eta * v0**2 / (k * dT)


def nahme_number(b: float, eta0: float, v0: float, k: float) -> float:
    """Nahme-Griffith number ``b eta0 v0^2/k``: temperature rise by dissipation against the rise that changes the viscosity."""
    return b * eta0 * v0**2 / k


def couette_constant_viscosity(xi, eta: float, v0: float, k: float):
    """Temperature rise ``T - T0 = (eta v0^2/2k) xi (1 - xi)`` in plane Couette flow with constant viscosity."""
    xi = np.asarray(xi, float)
    return eta * v0**2 / (2.0 * k) * xi * (1.0 - xi)


def couette_parameter(Na):
    """The parameter ``a = 2 arcsinh(sqrt(Na/8))`` of the exact solution."""
    na_arr = np.asarray(Na, float)
    if np.any(na_arr < 0.0):
        raise ValueError("Nahme-Griffith number Na must be non-negative")
    out = 2.0 * np.arcsinh(np.sqrt(na_arr / 8.0))
    return float(out) if np.ndim(Na) == 0 else out


def couette_exact(xi, Na: float):
    """Exact plane Couette flow with exponential viscosity: returns ``(theta, u)`` at the positions ``xi``.

    ``theta = ln(1 + Na/8) - 2 ln cosh(a (xi - 1/2))`` and ``u = [1 + tanh(a (xi - 1/2))/tanh(a/2)]/2``.
    """
    if Na < 0.0:
        raise ValueError("Nahme-Griffith number Na must be non-negative")
    scalar = np.ndim(xi) == 0
    xi_arr = np.asarray(xi, float)
    if Na == 0.0:
        if scalar:
            return 0.0, float(xi_arr)
        return np.zeros_like(xi_arr), xi_arr.copy()
    a = float(couette_parameter(Na))
    theta = np.log1p(Na / 8.0) - 2.0 * np.log(np.cosh(a * (xi_arr - 0.5)))
    u = 0.5 * (1.0 + np.tanh(a * (xi_arr - 0.5)) / np.tanh(0.5 * a))
    if scalar:
        return float(theta), float(u)
    return theta, u


def couette_stress_ratio(Na):
    """Shear stress divided by its isothermal value ``eta0 v0/B``: ``a/sinh(a)``."""
    a = np.asarray(couette_parameter(Na), float)
    small = a < 1e-4
    out = np.where(small, 1.0 - a**2 / 6.0 + 7.0 * a**4 / 360.0, a / np.sinh(np.where(small, 1.0, a)))
    return float(out) if np.ndim(Na) == 0 else out


def couette_theta_max(Na):
    """Largest dimensionless temperature rise, at the mid-plane: ``ln(1 + Na/8)``."""
    na_arr = np.asarray(Na, float)
    if np.any(na_arr < 0.0):
        raise ValueError("Nahme-Griffith number Na must be non-negative")
    out = np.log1p(na_arr / 8.0)
    return float(out) if np.ndim(Na) == 0 else out


def stress_parameter(Na):
    """Dimensionless squared stress ``lambda = b tau^2 B^2/(k eta0) = Na (a/sinh a)^2`` reached at the number ``Na``."""
    return np.asarray(Na, float) * couette_stress_ratio(Na) ** 2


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
    return float(8.0 * h**2 / np.cosh(h) ** 2), float(8.0 * np.sinh(h) ** 2)


def adiabatic_rise(t, b: float, eta0: float, rate: float, rho_c: float):
    """Temperature rise without heat loss at a fixed shear rate: ``(1/b) ln(1 + b eta0 rate^2 t/(rho c))``."""
    t = np.asarray(t, float)
    if b == 0.0:
        return eta0 * rate**2 * t / rho_c
    return np.log1p(b * eta0 * rate**2 * t / rho_c) / b


def barus_inlet_pressure(dp0, a_p: float):
    """Inlet pressure of tube flow with the viscosity ``eta0 exp(a_p p)``: ``-ln(1 - a_p dp0)/a_p``.

    ``dp0`` is the pressure drop that the same flow rate would need with the viscosity ``eta0`` everywhere; the
    outlet is at zero pressure.  No steady flow exists for ``a_p dp0 >= 1``.
    """
    dp0 = np.asarray(dp0, float)
    if np.any(a_p * dp0 >= 1.0):
        raise ValueError("no steady flow: a_p * dp0 must be below 1")
    if a_p == 0.0:
        return float(dp0) if np.ndim(dp0) == 0 else dp0.copy()
    out = -np.log1p(-a_p * dp0) / a_p
    return float(out) if np.ndim(dp0) == 0 else out
