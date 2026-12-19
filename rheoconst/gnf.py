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
    return m * np.asarray(rate, float) ** (n - 1.0)


def cross(rate, eta0: float, eta_inf: float, K: float, n: float):
    """Cross viscosity ``eta_inf + (eta0 - eta_inf)/(1 + (K rate)**(1 - n))``."""
    rate = np.asarray(rate, float)
    return eta_inf + (eta0 - eta_inf) / (1.0 + (K * rate) ** (1.0 - n))


def carreau_yasuda(rate, eta0: float, eta_inf: float, lam: float, n: float, a: float = 2.0):
    """Carreau-Yasuda viscosity ``eta_inf + (eta0 - eta_inf) [1 + (lam rate)**a]**((n - 1)/a)``; Carreau for ``a = 2``."""
    rate = np.asarray(rate, float)
    return eta_inf + (eta0 - eta_inf) * (1.0 + (lam * rate) ** a) ** ((n - 1.0) / a)


def ellis_rate(tau, eta0: float, tau_half: float, alpha: float):
    """Ellis model, explicit in the stress: ``rate = (tau/eta0) [1 + (|tau|/tau_half)**(alpha - 1)]``."""
    tau = np.asarray(tau, float)
    return tau / eta0 * (1.0 + (np.abs(tau) / tau_half) ** (alpha - 1.0))


def ellis_viscosity(tau, eta0: float, tau_half: float, alpha: float):
    """Viscosity of the Ellis model at the stress ``tau``; it is ``eta0/2`` at ``tau = tau_half``."""
    tau = np.asarray(tau, float)
    return eta0 / (1.0 + (np.abs(tau) / tau_half) ** (alpha - 1.0))


def stress_tensor(L, viscosity, p: float = 0.0) -> np.ndarray:
    """Total stress ``-p I + 2 eta(rate) D`` of a generalised Newtonian liquid, with ``rate = sqrt(-II_2D)``."""
    rate = shear_rate(L)
    eta = float(viscosity(rate)) if rate > 0 else float(viscosity(1e-300))
    return -p * np.eye(3) + 2.0 * eta * rate_of_deformation(L)


def reiner_rivlin(L, eta1: float, eta2: float, p: float = 0.0) -> np.ndarray:
    """Reiner-Rivlin stress ``-p I + eta1 (2D) + eta2 (2D)^2`` with constant coefficients."""
    A = 2.0 * rate_of_deformation(L)
    return -p * np.eye(3) + eta1 * A + eta2 * A @ A


def rate_from_stress(tau, viscosity, lo: float = 1e-12, hi: float = 1e12, iterations: int = 200):
    """Shear rate at which ``eta(rate) rate = tau``, by bisection in ``log(rate)`` (stress increasing with rate)."""
    tau = np.asarray(tau, float)
    a = np.full(tau.shape, np.log(lo))
    b = np.full(tau.shape, np.log(hi))
    for _ in range(iterations):
        mid = 0.5 * (a + b)
        r = np.exp(mid)
        below = viscosity(r) * r < np.abs(tau)
        a = np.where(below, mid, a)
        b = np.where(below, b, mid)
    out = np.exp(0.5 * (a + b)) * np.sign(tau)
    return np.where(tau == 0.0, 0.0, out)


def tube_flow_rate(tau_w: float, R: float, rate_function, order: int = 60) -> float:
    """Flow rate in a tube, ``Q = (pi R^3 / tau_w^3) int_0^tau_w tau^2 rate(tau) d tau``."""
    tau, w = gauss_nodes(0.0, tau_w, order)
    return float(np.pi * R**3 / tau_w**3 * np.sum(w * tau**2 * rate_function(tau)))


def tube_velocity(r, tau_w: float, R: float, rate_function, order: int = 40) -> np.ndarray:
    """Axial velocity in a tube, ``v(r) = int_r^R rate(tau_w r'/R) dr'`` (no slip at the wall)."""
    r = np.atleast_1d(np.asarray(r, float))
    out = np.empty_like(r)
    for k, rk in enumerate(r):
        x, w = gauss_nodes(rk, R, order)
        out[k] = np.sum(w * rate_function(tau_w * x / R))
    return out


def tube_power_law(tau_w: float, R: float, m: float, n: float):
    """Power-law liquid in a tube: flow rate, wall shear rate and a function for the velocity profile.

    ``Q = pi n R^3/(3n + 1) (tau_w/m)**(1/n)`` and ``v(r) = n R/(n + 1) (tau_w/m)**(1/n) [1 - (r/R)**(1 + 1/n)]``.
    """
    gw = (tau_w / m) ** (1.0 / n)
    Q = np.pi * n * R**3 / (3.0 * n + 1.0) * gw

    def velocity(r):
        return n * R / (n + 1.0) * gw * (1.0 - (np.asarray(r, float) / R) ** (1.0 + 1.0 / n))

    return Q, gw, velocity


def slit_flow_rate(tau_w: float, B: float, rate_function, order: int = 60) -> float:
    """Flow rate per width in a slit of gap ``B``, ``Q/W = (B^2 / (2 tau_w^2)) int_0^tau_w tau rate(tau) d tau``."""
    tau, w = gauss_nodes(0.0, tau_w, order)
    return float(B**2 / (2.0 * tau_w**2) * np.sum(w * tau * rate_function(tau)))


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
    y, w = gauss_nodes(0.0, B, order)
    tz = G * (y - 0.5 * B)

    def transverse_speed(td):
        tau = np.sqrt(tz**2 + td**2)
        return np.sum(w * td * tau ** (1.0 / n - 1.0)) / m ** (1.0 / n)

    if V == 0.0:
        td = 0.0
    else:
        lo, hi = 0.0, 1.0
        while transverse_speed(hi) < V:
            hi *= 2.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if transverse_speed(mid) < V:
                lo = mid
            else:
                hi = mid
        td = 0.5 * (lo + hi)
    tau = np.sqrt(tz**2 + td**2)
    gz = -tz * tau ** (1.0 / n - 1.0) / m ** (1.0 / n)  # dv_z/dy; the stress on the liquid below is -tz
    # Q/W = int v_z dy = -int (y - B/2) (dv_z/dy) dy  (integration by parts, v_z = 0 at both walls)
    return float(-np.sum(w * (y - 0.5 * B) * gz)), float(td)
