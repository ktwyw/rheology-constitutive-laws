"""Generalised Newtonian liquids: viscosity models and pressure-driven flow in tubes and slits (Chapter 6).

A *viscosity function* maps the shear rate (the magnitude ``sqrt(-II_2D)`` of the rate of deformation) to the
viscosity.  In a tube or slit the shear stress is linear in the distance from the centre, so the flow rate
is an integral over the stress of the *rate function* ``rate(tau)``, the inverse of ``tau = eta(rate) rate``.
Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .equilibrium import gauss_nodes
from .kinematics import rate_of_deformation, shear_rate

__all__ = [
    "power_law",
    "cross",
    "carreau_yasuda",
    "ellis_rate",
    "ellis_viscosity",
    "stress_tensor",
    "reiner_rivlin",
    "rate_from_stress",
    "tube_flow_rate",
    "tube_velocity",
    "tube_power_law",
    "slit_flow_rate",
    "slit_power_law",
    "wall_shear_rate_tube",
    "cross_flow_slit",
]


def power_law(rate, m: float, n: float):
    """Power-law viscosity ``m rate**(n - 1)``."""
    r = np.asarray(rate, float)
    if np.any(r < 0.0):
        raise ValueError("shear rate must be non-negative")
    with np.errstate(divide="ignore"):
        out = m * r ** (n - 1.0)
    return float(out) if np.ndim(rate) == 0 else out


def cross(rate, eta0: float, eta_inf: float, K: float, n: float):
    """Cross viscosity ``eta_inf + (eta0 - eta_inf)/(1 + (K rate)**(1 - n))``."""
    r = np.asarray(rate, float)
    if np.any(r < 0.0):
        raise ValueError("shear rate must be non-negative")
    out = eta_inf + (eta0 - eta_inf) / (1.0 + (K * r) ** (1.0 - n))
    return float(out) if np.ndim(rate) == 0 else out


def carreau_yasuda(rate, eta0: float, eta_inf: float, lam: float, n: float, a: float = 2.0):
    """Carreau-Yasuda viscosity ``eta_inf + (eta0 - eta_inf) [1 + (lam rate)**a]**((n - 1)/a)``; Carreau for ``a = 2``."""
    r = np.asarray(rate, float)
    if np.any(r < 0.0):
        raise ValueError("shear rate must be non-negative")
    out = eta_inf + (eta0 - eta_inf) * (1.0 + (lam * r) ** a) ** ((n - 1.0) / a)
    return float(out) if np.ndim(rate) == 0 else out


def ellis_rate(tau, eta0: float, tau_half: float, alpha: float):
    """Ellis model, explicit in the stress: ``rate = (tau/eta0) [1 + (|tau|/tau_half)**(alpha - 1)]``."""
    t = np.asarray(tau, float)
    with np.errstate(over="ignore", divide="ignore"):
        ratio = np.where(t == 0.0, 0.0, (np.abs(t) / tau_half) ** (alpha - 1.0))
        out = np.where(t == 0.0, 0.0, (t / eta0) * (1.0 + ratio))
    return float(out) if np.ndim(tau) == 0 else out


def ellis_viscosity(tau, eta0: float, tau_half: float, alpha: float):
    """Viscosity of the Ellis model at the stress ``tau``; it is ``eta0/2`` at ``tau = tau_half``."""
    t = np.asarray(tau, float)
    at = np.abs(t)
    # Overflow-safe evaluation at steep exponents alpha >> 10
    safe_at = np.where(at > 0.0, at, 1.0)
    log_term = (alpha - 1.0) * np.log(safe_at / tau_half)
    out = np.where(
        at == 0.0,
        eta0 if alpha >= 1.0 else 0.0,
        np.where(log_term > 700.0, 0.0, eta0 / (1.0 + np.exp(np.minimum(log_term, 700.0)))),
    )
    return float(out) if np.ndim(tau) == 0 else out


def stress_tensor(L, viscosity, p: float = 0.0) -> np.ndarray:
    """Total stress ``-p I + 2 eta(rate) D`` of a generalised Newtonian liquid, with ``rate = sqrt(-II_2D)``."""
    D = rate_of_deformation(L)
    rate = shear_rate(L)
    if rate == 0.0:
        return -p * np.eye(3)
    eta = float(viscosity(rate))
    return -p * np.eye(3) + 2.0 * eta * D


def reiner_rivlin(L, eta1: float, eta2: float, p: float = 0.0) -> np.ndarray:
    """Reiner-Rivlin stress ``-p I + eta1 (2D) + eta2 (2D)^2`` with constant coefficients."""
    A = 2.0 * rate_of_deformation(L)
    return -p * np.eye(3) + eta1 * A + eta2 * A @ A


def rate_from_stress(tau, viscosity, lo: float = 1e-12, hi: float = 1e12, iterations: int = 200):
    """Shear rate at which ``eta(rate) rate = tau``, by bisection in ``log(rate)`` (stress increasing with rate)."""
    scalar = np.ndim(tau) == 0
    tau_arr = np.asarray(tau, float)
    if np.any(~np.isfinite(tau_arr)) or lo <= 0.0 or hi <= lo:
        raise ValueError("tau must be finite and 0 < lo < hi")
    at = np.abs(tau_arr)
    nz = at > 0.0
    a = np.full(tau_arr.shape, np.log(lo), dtype=float)
    b = np.full(tau_arr.shape, np.log(hi), dtype=float)
    if np.any(nz):
        # Dynamically expand log-brackets where needed so extreme low/high stresses never clamp silently
        for _ in range(80):
            need_lo = nz & (viscosity(np.exp(a)) * np.exp(a) > at)
            if not np.any(need_lo):
                break
            a = np.where(need_lo, a - 10.0, a)
            if np.any(a < -705.0):
                raise ValueError("stress lies below representable positive shear-rate range")
        for _ in range(80):
            with np.errstate(over="ignore"):
                r_hi = np.exp(np.minimum(b, 705.0))
                s_hi = viscosity(r_hi) * r_hi
            need_hi = nz & (s_hi < at)
            if not np.any(need_hi):
                break
            if np.any(need_hi & (b >= 705.0)):
                raise ValueError("stress exceeds representable shear-rate range")
            b = np.where(need_hi, np.minimum(b + 10.0, 705.0), b)
        for _ in range(iterations):
            mid = 0.5 * (a + b)
            r = np.exp(mid)
            with np.errstate(over="ignore"):
                below = viscosity(r) * r < at
            a = np.where(below, mid, a)
            b = np.where(below, b, mid)
    out = np.where(tau_arr == 0.0, 0.0, np.exp(0.5 * (a + b)) * np.sign(tau_arr))
    return float(out) if scalar else out


def tube_flow_rate(tau_w: float, R: float, rate_function, order: int = 60) -> float:
    """Flow rate in a tube, ``Q = (pi R^3 / tau_w^3) int_0^tau_w tau^2 rate(tau) d tau``."""
    if R <= 0.0:
        raise ValueError("R must be positive")
    if tau_w == 0.0:
        return 0.0
    xi, w = gauss_nodes(0.0, 1.0, order)
    return float(np.pi * R**3 * np.sum(w * xi**2 * rate_function(tau_w * xi)))


def tube_velocity(r, tau_w: float, R: float, rate_function, order: int = 40) -> np.ndarray:
    """Axial velocity in a tube, ``v(r) = int_r^R rate(tau_w r'/R) dr'`` (no slip at the wall)."""
    r_arr = np.atleast_1d(np.asarray(r, float))
    out = np.empty_like(r_arr)
    for k, rk in enumerate(r_arr):
        x, w = gauss_nodes(abs(float(rk)), R, order)
        out[k] = np.sum(w * rate_function(tau_w * x / R))
    return out


def tube_power_law(tau_w: float, R: float, m: float, n: float):
    """Power-law liquid in a tube: flow rate, wall shear rate and a function for the velocity profile.

    ``Q = pi n R^3/(3n + 1) (tau_w/m)**(1/n)`` and ``v(r) = n R/(n + 1) (tau_w/m)**(1/n) [1 - (|r|/R)**(1 + 1/n)]``.
    """
    if R <= 0.0 or m <= 0.0 or n <= 0.0:
        raise ValueError("R, m and n must be positive")
    gw = np.sign(tau_w) * (abs(tau_w) / m) ** (1.0 / n) if tau_w != 0.0 else 0.0
    Q = np.pi * n * R**3 / (3.0 * n + 1.0) * gw

    def velocity(r):
        return n * R / (n + 1.0) * gw * (1.0 - (np.abs(np.asarray(r, float)) / R) ** (1.0 + 1.0 / n))

    return Q, gw, velocity


def slit_flow_rate(tau_w: float, B: float, rate_function, order: int = 60) -> float:
    """Flow rate per width in a slit of gap ``B``, ``Q/W = (B^2 / (2 tau_w^2)) int_0^tau_w tau rate(tau) d tau``."""
    if B <= 0.0:
        raise ValueError("B must be positive")
    if tau_w == 0.0:
        return 0.0
    xi, w = gauss_nodes(0.0, 1.0, order)
    return float(0.5 * B**2 * np.sum(w * xi * rate_function(tau_w * xi)))


def slit_power_law(tau_w: float, B: float, m: float, n: float) -> tuple[float, float]:
    """Power-law liquid in a slit: flow rate per width ``n B^2/(2(2n + 1)) (tau_w/m)**(1/n)`` and wall shear rate."""
    gw = (tau_w / m) ** (1.0 / n)
    return n * B**2 / (2.0 * (2.0 * n + 1.0)) * gw, gw


def wall_shear_rate_tube(Q, tau_w, R: float) -> np.ndarray:
    """Wall shear rate from flow rates at several wall stresses, ``(Q/(pi R^3)) (3 + d ln Q / d ln tau_w)``.

    The derivative is taken numerically from the data (second-order differences in the logarithms).
    """
    Q, tau_w = np.asarray(Q, float), np.asarray(tau_w, float)
    slope = np.gradient(np.log(Q), np.log(tau_w))
    return Q / (np.pi * R**3) * (3.0 + slope)


def cross_flow_slit(G: float, V: float, B: float, m: float, n: float, order: int = 80) -> tuple[float, float]:
    """Pressure flow of a power-law liquid along a slit whose upper wall also moves sideways with the speed ``V``.

    ``G`` is the pressure drop per length along the slit and ``B`` the gap.  The axial shear stress is
    ``G (y - B/2)`` and the transverse shear stress ``tau_d`` is uniform; the viscosity depends on the magnitude of
    the total rate of deformation.  ``tau_d`` is found by bisection from the transverse speed of the wall.  Returns
    the axial flow rate per width and ``tau_d``.
    """
    if B <= 0.0 or m <= 0.0 or n <= 0.0:
        raise ValueError("B, m and n must be positive")
    y, w = gauss_nodes(0.0, B, order)
    tz = G * (y - 0.5 * B)

    def transverse_speed(td_pos):
        tau_loc = np.hypot(tz, td_pos)
        safe_tau = np.where(tau_loc > 0.0, tau_loc, 1.0)
        factor = np.where(tau_loc > 0.0, safe_tau ** (1.0 / n - 1.0), 0.0)
        return np.sum(w * td_pos * factor) / m ** (1.0 / n)

    v_abs = abs(float(V))
    if v_abs == 0.0:
        td = 0.0
    else:
        lo, hi = 0.0, 1.0
        while transverse_speed(hi) < v_abs:
            hi *= 2.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if transverse_speed(mid) < v_abs:
                lo = mid
            else:
                hi = mid
        td = float(np.copysign(0.5 * (lo + hi), V))
    tau = np.hypot(tz, td)
    safe_tau = np.where(tau > 0.0, tau, 1.0)
    gz = np.where(tau > 0.0, -tz * safe_tau ** (1.0 / n - 1.0) / m ** (1.0 / n), 0.0)
    # Q/W = int v_z dy = -int (y - B/2) (dv_z/dy) dy  (integration by parts, v_z = 0 at both walls)
    return float(-np.sum(w * (y - 0.5 * B) * gz)), float(td)
