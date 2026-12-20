"""Generalised Newtonian liquids: viscosity models and pressure-driven flow in tubes and slits (Chapter 6).

A *viscosity function* maps the shear rate (the magnitude ``sqrt(-II_2D)`` of the rate of deformation) to the
viscosity.  In a tube or slit the shear stress is linear in the distance from the centre, so the flow rate
is an integral over the stress of the *rate function* ``rate(tau)``, the inverse of ``tau = eta(rate) rate``.
Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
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
    r = as_real_array(rate, "rate", non_negative=True)
    m_val = as_real_float(m, "m", positive=True)
    n_val = as_real_float(n, "n", positive=True)
    with np.errstate(divide="ignore"):
        out = (m_val * r ** (n_val - 1.0)) + 0.0
    return float(out) + 0.0 if np.ndim(rate) == 0 else out


def cross(rate, eta0: float, eta_inf: float, K: float, n: float):
    """Cross viscosity ``eta_inf + (eta0 - eta_inf)/(1 + (K rate)**(1 - n))``."""
    r = as_real_array(rate, "rate", non_negative=True)
    eta0_val = as_real_float(eta0, "eta0", non_negative=True)
    eta_inf_val = as_real_float(eta_inf, "eta_inf", non_negative=True)
    K_val = as_real_float(K, "K", non_negative=True)
    n_val = as_real_float(n, "n")
    if n_val > 1.0:
        raise ValueError("Cross exponent n must not exceed 1")
    p = 1.0 - n_val
    x = K_val * r
    big = x > 1.0
    xs = np.where(big, 1.0, x)
    inv_x = np.where(big, 1.0 / np.where(big, x, 1.0), 0.0)
    xm = inv_x**p
    fac = np.where(big, xm / (1.0 + xm), 1.0 / (1.0 + xs**p))
    out = (eta_inf_val + (eta0_val - eta_inf_val) * fac) + 0.0
    return float(out) + 0.0 if np.ndim(rate) == 0 else out


def carreau_yasuda(rate, eta0: float, eta_inf: float, lam: float, n: float, a: float = 2.0):
    """Carreau-Yasuda viscosity ``eta_inf + (eta0 - eta_inf) [1 + (lam rate)**a]**((n - 1)/a)`` (Carreau: ``a = 2``)."""
    r = as_real_array(rate, "rate", non_negative=True)
    eta0_val = as_real_float(eta0, "eta0", non_negative=True)
    eta_inf_val = as_real_float(eta_inf, "eta_inf", non_negative=True)
    lam_val = as_real_float(lam, "lam", non_negative=True)
    n_val = as_real_float(n, "n")
    a_val = as_real_float(a, "a", positive=True)
    x = lam_val * r
    big = x > 1.0
    x_small = np.where(big, 0.0, x)
    xs = np.where(big, 1.0 / np.where(big, x, 1.0), 0.0)
    log_fac = np.where(
        big,
        (n_val - 1.0) * np.log(np.where(big, x, 1.0)) + ((n_val - 1.0) / a_val) * np.log1p(xs**a_val),
        ((n_val - 1.0) / a_val) * np.log1p(x_small**a_val),
    )
    out = (eta_inf_val + (eta0_val - eta_inf_val) * np.exp(log_fac)) + 0.0
    return float(out) + 0.0 if np.ndim(rate) == 0 else out


def ellis_rate(tau, eta0: float, tau_half: float, alpha: float):
    """Ellis model, explicit in the stress: ``rate = (tau/eta0) [1 + (|tau|/tau_half)**(alpha - 1)]``."""
    t = as_real_array(tau, "tau")
    eta0_val = as_real_float(eta0, "eta0", positive=True)
    tau_half_val = as_real_float(tau_half, "tau_half", positive=True)
    alpha_val = as_real_float(alpha, "alpha", positive=True)
    safe_t = np.where(t == 0.0, tau_half_val, np.abs(t))
    with np.errstate(over="ignore"):
        ratio = np.where(t == 0.0, 0.0, (safe_t / tau_half_val) ** (alpha_val - 1.0))
        out = np.where(t == 0.0, 0.0, (t / eta0_val) * (1.0 + ratio)) + 0.0
    return float(out) + 0.0 if np.ndim(tau) == 0 else out


def ellis_viscosity(tau, eta0: float, tau_half: float, alpha: float):
    """Viscosity of the Ellis model at the stress ``tau``; it is ``eta0/2`` at ``tau = tau_half``."""
    t = as_real_array(tau, "tau")
    eta0_val = as_real_float(eta0, "eta0", positive=True)
    tau_half_val = as_real_float(tau_half, "tau_half", positive=True)
    alpha_val = as_real_float(alpha, "alpha", positive=True)
    at = np.abs(t)
    safe_at = np.where(at > 0.0, at, tau_half_val)
    log_term = (alpha_val - 1.0) * np.log(safe_at / tau_half_val)
    out = np.where(
        at == 0.0,
        eta0_val if alpha_val >= 1.0 else 0.0,
        np.where(log_term > 700.0, 0.0, eta0_val / (1.0 + np.exp(np.minimum(log_term, 700.0)))),
    )
    out = out + 0.0
    return float(out) + 0.0 if np.ndim(tau) == 0 else out


def stress_tensor(L, viscosity, p: float = 0.0) -> np.ndarray:
    """Total stress ``-p I + 2 eta(rate) D`` of a generalised Newtonian liquid, with ``rate = sqrt(-II_2D)``."""
    p_val = as_real_float(p, "p")
    D = rate_of_deformation(L)
    rate = shear_rate(L)
    if rate == 0.0:
        return (-p_val * np.eye(3)) + 0.0
    eta = as_real_float(viscosity(rate), "viscosity(rate)", non_negative=True)
    return (-p_val * np.eye(3) + 2.0 * eta * D) + 0.0


def reiner_rivlin(L, eta1: float, eta2: float, p: float = 0.0) -> np.ndarray:
    """Reiner-Rivlin stress ``-p I + eta1 (2D) + eta2 (2D)^2`` with constant coefficients."""
    eta1_val = as_real_float(eta1, "eta1")
    eta2_val = as_real_float(eta2, "eta2")
    p_val = as_real_float(p, "p")
    A = 2.0 * rate_of_deformation(L)
    return (-p_val * np.eye(3) + eta1_val * A + eta2_val * (A @ A)) + 0.0


def rate_from_stress(tau, viscosity, lo: float = 1e-12, hi: float = 1e12, iterations: int = 200):
    """Shear rate at which ``eta(rate) rate = tau``, by bisection in ``log(rate)`` (stress increasing with rate)."""
    scalar = np.ndim(tau) == 0
    tau_arr = as_real_array(tau, "tau")
    lo_val = as_real_float(lo, "lo", positive=True)
    hi_val = as_real_float(hi, "hi", positive=True)
    iterations = as_int_param(iterations, "iterations", min_value=1)
    if hi_val <= lo_val:
        raise ValueError("tau must be finite and 0 < lo < hi")
    at = np.abs(tau_arr)
    nz = at > 0.0
    a = np.full(tau_arr.shape, np.log(lo_val), dtype=float)
    b = np.full(tau_arr.shape, np.log(hi_val), dtype=float)
    if np.any(nz):
        for _ in range(80):
            r_lo = np.exp(a)
            with np.errstate(over="ignore"):
                s_lo = np.asarray(viscosity(r_lo), dtype=float) * r_lo
            if not np.all(np.isfinite(s_lo)) or np.any(s_lo < 0.0):
                raise ValueError("viscosity returned non-finite or negative stress")
            need_lo = nz & (s_lo > at)
            if not np.any(need_lo):
                break
            a = np.where(need_lo, a - 10.0, a)
            if np.any(a < -705.0):
                raise ValueError("stress lies below representable positive shear-rate range")
        for _ in range(80):
            r_hi = np.exp(np.minimum(b, 705.0))
            with np.errstate(over="ignore"):
                s_hi = np.asarray(viscosity(r_hi), dtype=float) * r_hi
            if not np.all(np.isfinite(s_hi)) or np.any(s_hi < 0.0):
                raise ValueError("viscosity returned non-finite or negative stress")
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
                s_hi = np.asarray(viscosity(r), dtype=float) * r
            if not np.all(np.isfinite(s_hi)) or np.any(s_hi < 0.0):
                raise ValueError("viscosity returned non-finite or negative stress")
            below = s_hi < at
            a = np.where(below, mid, a)
            b = np.where(below, b, mid)
    out = np.where(tau_arr == 0.0, 0.0, np.exp(0.5 * (a + b)) * np.sign(tau_arr)) + 0.0
    return float(out) + 0.0 if scalar else out


def tube_flow_rate(tau_w: float, R: float, rate_function, order: int = 60) -> float:
    """Flow rate in a tube, ``Q = (pi R^3 / tau_w^3) int_0^tau_w tau^2 rate(tau) d tau``."""
    tau_w_val = as_real_float(tau_w, "tau_w")
    R_val = as_real_float(R, "R", positive=True)
    order = as_int_param(order, "order", min_value=1)
    if tau_w_val == 0.0:
        return 0.0
    xi, w = gauss_nodes(0.0, 1.0, order)
    rates = as_real_array(rate_function(abs(tau_w_val) * xi), "rate_function")
    q = float(np.pi * R_val**3 * np.sum(w * xi**2 * rates))
    return float(np.sign(tau_w_val) * q) + 0.0


def tube_velocity(r, tau_w: float, R: float, rate_function, order: int = 40) -> np.ndarray:
    """Axial velocity in a tube, ``v(r) = int_r^R rate(tau_w r'/R) dr'`` (no slip at the wall)."""
    tau_w_val = as_real_float(tau_w, "tau_w")
    R_val = as_real_float(R, "R", positive=True)
    order = as_int_param(order, "order", min_value=1)
    r_raw = as_real_array(r, "r")
    if np.any(np.abs(r_raw) > R_val * (1.0 + 1e-12)):
        raise ValueError("|r| must not exceed R")
    r_arr = np.atleast_1d(r_raw)
    if tau_w_val == 0.0:
        return np.zeros_like(r_arr)
    flat = r_arr.ravel()
    out = np.empty_like(flat)
    sgn = float(np.sign(tau_w_val))
    tw_abs = abs(tau_w_val)
    for k, rk in enumerate(flat):
        rk_abs = min(abs(float(rk)), R_val)
        if rk_abs == R_val:
            out[k] = 0.0
            continue
        x, w = gauss_nodes(rk_abs, R_val, order)
        rates = as_real_array(rate_function(tw_abs * x / R_val), "rate_function")
        out[k] = sgn * float(np.sum(w * rates))
    return out.reshape(r_arr.shape) + 0.0


def tube_power_law(tau_w: float, R: float, m: float, n: float):
    """Power-law liquid in a tube: flow rate, wall shear rate and a function for the velocity profile.

    ``Q = pi n R^3/(3n + 1) (tau_w/m)**(1/n)`` and ``v(r) = n R/(n + 1) (tau_w/m)**(1/n) [1 - (|r|/R)**(1 + 1/n)]``.
    """
    tau_w_val = as_real_float(tau_w, "tau_w")
    R_val = as_real_float(R, "R", positive=True)
    m_val = as_real_float(m, "m", positive=True)
    n_val = as_real_float(n, "n", positive=True)
    gw = float(np.sign(tau_w_val) * (abs(tau_w_val) / m_val) ** (1.0 / n_val)) + 0.0 if tau_w_val != 0.0 else 0.0
    Q = float(np.pi * n_val * R_val**3 / (3.0 * n_val + 1.0) * gw) + 0.0

    def velocity(r):
        r_arr = as_real_array(r, "r")
        if np.any(np.abs(r_arr) > R_val * (1.0 + 1e-12)):
            raise ValueError("|r| must not exceed R")
        ratio = np.minimum(np.abs(r_arr) / R_val, 1.0)
        vel = (n_val * R_val / (n_val + 1.0) * gw * (1.0 - ratio ** (1.0 + 1.0 / n_val))) + 0.0
        return float(vel) + 0.0 if np.ndim(r) == 0 else vel

    return Q, gw, velocity


def slit_flow_rate(tau_w: float, B: float, rate_function, order: int = 60) -> float:
    """Flow rate per width in a slit of gap ``B``, ``Q/W = (B^2 / (2 tau_w^2)) int_0^tau_w tau rate(tau) d tau``."""
    tau_w_val = as_real_float(tau_w, "tau_w")
    B_val = as_real_float(B, "B", positive=True)
    order = as_int_param(order, "order", min_value=1)
    if tau_w_val == 0.0:
        return 0.0
    xi, w = gauss_nodes(0.0, 1.0, order)
    rates = as_real_array(rate_function(abs(tau_w_val) * xi), "rate_function")
    q = float(0.5 * B_val**2 * np.sum(w * xi * rates))
    return float(np.sign(tau_w_val) * q) + 0.0


def slit_power_law(tau_w: float, B: float, m: float, n: float) -> tuple[float, float]:
    """Power-law liquid in a slit: flow rate per width ``n B^2/(2(2n + 1)) (tau_w/m)**(1/n)`` and wall shear rate."""
    tau_w_val = as_real_float(tau_w, "tau_w")
    B_val = as_real_float(B, "B", positive=True)
    m_val = as_real_float(m, "m", positive=True)
    n_val = as_real_float(n, "n", positive=True)
    gw = float(np.sign(tau_w_val) * (abs(tau_w_val) / m_val) ** (1.0 / n_val)) + 0.0 if tau_w_val != 0.0 else 0.0
    q = float(n_val * B_val**2 / (2.0 * (2.0 * n_val + 1.0)) * gw) + 0.0
    return q, gw


def wall_shear_rate_tube(Q, tau_w, R: float) -> np.ndarray:
    """Wall shear rate from flow rates at several wall stresses, ``(Q/(pi R^3)) (3 + d ln Q / d ln tau_w)``.

    The derivative is taken numerically from the data (second-order differences in the logarithms).
    """
    Q_arr = as_real_array(Q, "Q", positive=True, ndim=1, min_size=2)
    tw_arr = as_real_array(tau_w, "tau_w", positive=True, ndim=1, min_size=2, strictly_increasing=True)
    R_val = as_real_float(R, "R", positive=True)
    if Q_arr.shape != tw_arr.shape:
        raise ValueError("Q and tau_w must have the same 1D shape")
    slope = np.gradient(np.log(Q_arr), np.log(tw_arr))
    return (Q_arr / (np.pi * R_val**3) * (3.0 + slope)) + 0.0


def cross_flow_slit(G: float, V: float, B: float, m: float, n: float, order: int = 80) -> tuple[float, float]:
    """Pressure flow of a power-law liquid along a slit whose upper wall also moves sideways with the speed ``V``.

    ``G`` is the pressure drop per length along the slit and ``B`` the gap.  The axial shear stress is
    ``G (y - B/2)`` and the transverse shear stress ``tau_d`` is uniform; the viscosity depends on the magnitude of
    the total rate of deformation.  ``tau_d`` is found by bisection from the transverse speed of the wall.  Returns
    the axial flow rate per width and ``tau_d``.
    """
    G_val = as_real_float(G, "G")
    V_val = as_real_float(V, "V")
    B_val = as_real_float(B, "B", positive=True)
    m_val = as_real_float(m, "m", positive=True)
    n_val = as_real_float(n, "n", positive=True)
    order = as_int_param(order, "order", min_value=1)
    v_abs = abs(V_val)
    if v_abs == 0.0:
        q0, _ = slit_power_law(0.5 * G_val * B_val, B_val, m_val, n_val)
        return float(q0) + 0.0, 0.0

    y, w = gauss_nodes(0.0, 0.5 * B_val, order)
    tz = G_val * (y - 0.5 * B_val)

    def transverse_speed(td_pos: float) -> float:
        tau_loc = np.hypot(tz, td_pos)
        safe_tau = np.where(tau_loc > 0.0, tau_loc, 1.0)
        rate_mag = np.where(tau_loc > 0.0, (safe_tau / m_val) ** (1.0 / n_val), 0.0)
        return float(2.0 * np.sum(w * (td_pos / safe_tau) * rate_mag))

    hi = 1.0
    if transverse_speed(hi) < v_abs:
        lo = hi
        while transverse_speed(hi) < v_abs:
            lo = hi
            hi *= 2.0
            if not np.isfinite(hi):
                raise ValueError("transverse wall speed exceeds representable stress range")
    else:
        while transverse_speed(hi) > v_abs and hi > 0.0:
            hi *= 0.5
        lo = hi
        hi = hi * 2.0 if hi > 0.0 else float(np.finfo(float).tiny)

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if transverse_speed(mid) < v_abs:
            lo = mid
        else:
            hi = mid
    td = float(np.copysign(0.5 * (lo + hi), V_val)) + 0.0
    tau = np.hypot(tz, td)
    safe_tau = np.where(tau > 0.0, tau, 1.0)
    rate_mag = np.where(tau > 0.0, (safe_tau / m_val) ** (1.0 / n_val), 0.0)
    gz = (-tz / safe_tau) * rate_mag
    # Q/W = int_0^B v_z dy = -2 int_0^{B/2} (y - B/2) (dv_z/dy) dy by midplane symmetry
    q = float(-2.0 * np.sum(w * (y - 0.5 * B_val) * gz)) + 0.0
    return q, td
