"""Viscoplastic (yield-stress) liquids: Bingham, Herschel-Bulkley and Casson models and their tube flow (Chapter 7).

Flow curves are given as ``stress(rate)`` for ``rate >= 0`` and as the inverse ``rate(stress)``, which is zero
below the yield stress.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
from .equilibrium import gauss_nodes
from .kinematics import invariants_2d, rate_of_deformation, shear_rate

__all__ = [
    "bingham_stress",
    "bingham_rate",
    "herschel_bulkley_stress",
    "herschel_bulkley_rate",
    "casson_stress",
    "casson_rate",
    "papanastasiou_stress",
    "biviscous_stress",
    "stress_tensor",
    "von_mises",
    "plug_radius",
    "buckingham_reiner",
    "tube_herschel_bulkley",
    "tube_flow_rate",
    "tube_velocity_bingham",
    "bottle_wall_stress",
    "sag_thickness",
    "fit_bingham",
    "fit_casson",
    "extension_parameter",
]


def bingham_stress(rate, tau_y: float, eta_p: float):
    """Bingham flow curve ``tau = tau_y + eta_p rate`` for ``rate > 0``."""
    r = as_real_array(rate, "rate", non_negative=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    ep = as_real_float(eta_p, "eta_p", positive=True)
    out = (ty + ep * r) + 0.0
    return float(out) + 0.0 if np.ndim(rate) == 0 else out


def bingham_rate(tau, tau_y: float, eta_p: float):
    """Shear rate of the Bingham model, zero for ``tau <= tau_y``."""
    t = as_real_array(tau, "tau")
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    ep = as_real_float(eta_p, "eta_p", positive=True)
    out = (np.maximum(t - ty, 0.0) / ep) + 0.0
    return float(out) + 0.0 if np.ndim(tau) == 0 else out


def herschel_bulkley_stress(rate, tau_y: float, m: float, n: float):
    """Herschel-Bulkley flow curve ``tau = tau_y + m rate**n``."""
    r = as_real_array(rate, "rate", non_negative=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    m_val = as_real_float(m, "m", positive=True)
    n_val = as_real_float(n, "n", positive=True)
    out = (ty + m_val * r**n_val) + 0.0
    return float(out) + 0.0 if np.ndim(rate) == 0 else out


def herschel_bulkley_rate(tau, tau_y: float, m: float, n: float):
    """Shear rate of the Herschel-Bulkley model, zero for ``tau <= tau_y``."""
    t = as_real_array(tau, "tau")
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    m_val = as_real_float(m, "m", positive=True)
    n_val = as_real_float(n, "n", positive=True)
    out = ((np.maximum(t - ty, 0.0) / m_val) ** (1.0 / n_val)) + 0.0
    return float(out) + 0.0 if np.ndim(tau) == 0 else out


def casson_stress(rate, tau_y: float, eta_c: float):
    """Casson flow curve ``sqrt(tau) = sqrt(tau_y) + sqrt(eta_c rate)``."""
    r = as_real_array(rate, "rate", non_negative=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    ec = as_real_float(eta_c, "eta_c", positive=True)
    out = ((np.sqrt(ty) + np.sqrt(ec * r)) ** 2) + 0.0
    return float(out) + 0.0 if np.ndim(rate) == 0 else out


def casson_rate(tau, tau_y: float, eta_c: float):
    """Shear rate of the Casson model, zero for ``tau <= tau_y``."""
    t = as_real_array(tau, "tau")
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    ec = as_real_float(eta_c, "eta_c", positive=True)
    t_pos = np.maximum(t, 0.0)
    out = (np.maximum(np.sqrt(t_pos) - np.sqrt(ty), 0.0) ** 2 / ec) + 0.0
    return float(out) + 0.0 if np.ndim(tau) == 0 else out


def papanastasiou_stress(rate, tau_y: float, m: float, n: float, a: float):
    """Regularised Herschel-Bulkley curve ``tau = tau_y (1 - exp(-a rate)) + m rate**n`` (no yield surface)."""
    r = as_real_array(rate, "rate", non_negative=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    m_val = as_real_float(m, "m", positive=True)
    n_val = as_real_float(n, "n", positive=True)
    a_val = as_real_float(a, "a", positive=True)
    out = (ty * (-np.expm1(-a_val * r)) + m_val * r**n_val) + 0.0
    return float(out) + 0.0 if np.ndim(rate) == 0 else out


def biviscous_stress(rate, tau_y: float, eta_p: float, eta_r: float):
    """Two-viscosity model: ``eta_r rate`` below the critical rate ``tau_y/(eta_r - eta_p)``, Bingham above it."""
    r = as_real_array(rate, "rate", non_negative=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    ep = as_real_float(eta_p, "eta_p", positive=True)
    er = as_real_float(eta_r, "eta_r", positive=True)
    if er <= ep:
        raise ValueError("biviscous_stress requires tau_y >= 0 and eta_r > eta_p > 0")
    out = np.where(r < ty / (er - ep), er * r, ty + ep * r) + 0.0
    return float(out) + 0.0 if np.ndim(rate) == 0 else out


def stress_tensor(L, stress_function) -> np.ndarray:
    """Extra stress ``(tau(rate)/rate) 2D`` of a viscoplastic liquid that is flowing at the velocity gradient ``L``."""
    D = rate_of_deformation(L)
    rate = shear_rate(L)
    if rate == 0.0:
        return np.zeros((3, 3))
    s_val = as_real_float(stress_function(rate), "stress_function(rate)", non_negative=True)
    return (s_val / rate * 2.0 * D) + 0.0


def von_mises(T) -> float:
    """Magnitude ``sqrt(tau' : tau' / 2)`` of the deviatoric part of a stress tensor (the von Mises measure)."""
    T_arr = as_real_array(T, "T", shape=(3, 3))
    dev = T_arr - float(np.trace(T_arr)) / 3.0 * np.eye(3)
    s = float(np.max(np.abs(dev)))
    if s == 0.0:
        return 0.0
    ds = dev / s
    return float(s * np.sqrt(0.5 * np.sum(ds * ds))) + 0.0


def plug_radius(tau_w, tau_y: float, R: float):
    """Radius of the unyielded plug in tube flow, ``R tau_y/|tau_w|`` (the whole tube if ``|tau_w| <= tau_y``)."""
    R_val = as_real_float(R, "R", positive=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    scalar = np.ndim(tau_w) == 0
    at = np.abs(as_real_array(tau_w, "tau_w"))
    safe = np.where(at > ty, at, 1.0)
    out = (R_val * np.where(at <= ty, 1.0, ty / safe)) + 0.0
    return float(out) + 0.0 if scalar else out


def buckingham_reiner(tau_w, R: float, tau_y: float, eta_p: float):
    """Bingham tube flow rate ``(pi R^3 tau_w / 4 eta_p)(1 - 4 x/3 + x^4/3)``, ``x = tau_y/|tau_w|``."""
    R_val = as_real_float(R, "R", positive=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    ep = as_real_float(eta_p, "eta_p", positive=True)
    scalar = np.ndim(tau_w) == 0
    tw = as_real_array(tau_w, "tau_w")
    a = np.abs(tw)
    d = np.maximum(a - ty, 0.0)
    safe_a = np.where(a > ty, a, 1.0)
    q_mag = np.pi * R_val**3 * d**2 * (3.0 * a**2 + 2.0 * a * ty + ty**2) / (12.0 * ep * safe_a**3)
    out = np.where(a > ty, np.sign(tw) * q_mag, 0.0) + 0.0
    return float(out) + 0.0 if scalar else out


def tube_herschel_bulkley(tau_w, R: float, tau_y: float, m: float, n: float):
    """Closed-form flow rate of a Herschel-Bulkley liquid in a tube (zero for ``|tau_w| <= tau_y``)."""
    R_val = as_real_float(R, "R", positive=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    m_val = as_real_float(m, "m", positive=True)
    n_val = as_real_float(n, "n", positive=True)
    scalar = np.ndim(tau_w) == 0
    tw = as_real_array(tau_w, "tau_w")
    a = np.abs(tw)
    d = np.maximum(a - ty, 0.0)
    safe_a = np.where(a > ty, a, 1.0)
    bracket = d**2 / (3.0 * n_val + 1.0) + 2.0 * ty * d / (2.0 * n_val + 1.0) + ty**2 / (n_val + 1.0)
    q_mag = np.pi * R_val**3 * n_val * d ** (1.0 + 1.0 / n_val) / (m_val ** (1.0 / n_val) * safe_a**3) * bracket
    out = np.where(a > ty, np.sign(tw) * q_mag, 0.0) + 0.0
    return float(out) + 0.0 if scalar else out


def tube_flow_rate(tau_w: float, R: float, rate_function, tau_y: float, order: int = 60) -> float:
    """Tube flow rate ``(pi R^3/tau_w^3) int_{tau_y}^{tau_w} tau^2 rate(tau) d tau`` for any yield-stress model."""
    tw_val = as_real_float(tau_w, "tau_w")
    R_val = as_real_float(R, "R", positive=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    order = as_int_param(order, "order", min_value=1)
    if abs(tw_val) <= ty:
        return 0.0
    tw = abs(tw_val)
    tau, w = gauss_nodes(ty, tw, order)
    rates = as_real_array(rate_function(tau), "rate_function")
    q = float(np.pi * R_val**3 / tw**3 * np.sum(w * tau**2 * rates))
    return float(np.copysign(q, tw_val)) + 0.0


def tube_velocity_bingham(r, tau_w: float, R: float, tau_y: float, eta_p: float):
    """Velocity profile of a Bingham liquid in a tube, with the plug for ``|r| <= R tau_y/|tau_w|``."""
    tw_val = as_real_float(tau_w, "tau_w")
    R_val = as_real_float(R, "R", positive=True)
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    ep = as_real_float(eta_p, "eta_p", positive=True)
    scalar = np.ndim(r) == 0
    r_arr = as_real_array(r, "r")
    if np.any(np.abs(r_arr) > R_val * (1.0 + 1e-12)):
        raise ValueError("|r| must not exceed R")
    tw_abs = abs(tw_val)
    if tw_abs <= ty:
        return 0.0 if scalar else np.zeros_like(r_arr)
    s = np.minimum(np.maximum(R_val - np.abs(r_arr), 0.0), R_val * (tw_abs - ty) / tw_abs)
    vel = (np.sign(tw_val) * (s / (2.0 * ep)) * (2.0 * (tw_abs - ty) - tw_abs * (s / R_val))) + 0.0
    return float(vel) + 0.0 if scalar else vel


def bottle_wall_stress(rho: float, g: float, H: float, D: float, L: float) -> float:
    """Wall shear stress in the neck (diameter ``D``, length ``L``) of an inverted bottle under the head ``H``."""
    rho_val = as_real_float(rho, "rho", positive=True)
    g_val = as_real_float(g, "g", positive=True)
    H_val = as_real_float(H, "H", non_negative=True)
    D_val = as_real_float(D, "D", positive=True)
    L_val = as_real_float(L, "L", positive=True)
    return float(rho_val * g_val * H_val * D_val / (4.0 * L_val)) + 0.0


def sag_thickness(tau_y: float, rho: float, g: float, angle: float = np.pi / 2) -> float:
    """Largest thickness of a layer that stays on a wall inclined at ``angle`` (in ``(0, pi)``) to the horizontal."""
    ty = as_real_float(tau_y, "tau_y", non_negative=True)
    rho_val = as_real_float(rho, "rho", positive=True)
    g_val = as_real_float(g, "g", positive=True)
    ang = as_real_float(angle, "angle")
    s = float(np.sin(ang))
    if not (0.0 < ang < np.pi) or s <= 1e-15:
        raise ValueError("require tau_y >= 0, rho > 0, g > 0 and angle in (0, pi)")
    return float(ty / (rho_val * g_val * s)) + 0.0


def fit_bingham(rate, stress) -> tuple[float, float]:
    """Least-squares Bingham constants ``(tau_y, eta_p)`` from flow-curve data (linear fit of stress on rate)."""
    r_arr = as_real_array(rate, "rate", non_negative=True, ndim=1, min_size=2)
    s_arr = as_real_array(stress, "stress", non_negative=True, ndim=1, min_size=2)
    if r_arr.shape != s_arr.shape or np.ptp(r_arr) == 0.0:
        raise ValueError("rate and stress must have matching 1D shapes with at least two distinct rates")
    eta_p, tau_y = np.polyfit(r_arr, s_arr, 1)
    return float(tau_y) + 0.0, float(eta_p) + 0.0


def fit_casson(rate, stress) -> tuple[float, float]:
    """Least-squares Casson constants ``(tau_y, eta_c)`` from a linear fit of ``sqrt(stress)`` on ``sqrt(rate)``."""
    r_arr = as_real_array(rate, "rate", non_negative=True, ndim=1, min_size=2)
    s_arr = as_real_array(stress, "stress", non_negative=True, ndim=1, min_size=2)
    if r_arr.shape != s_arr.shape or np.ptp(r_arr) == 0.0:
        raise ValueError("rate and stress must have matching 1D shapes with at least two distinct rates")
    slope, icpt = np.polyfit(np.sqrt(r_arr), np.sqrt(s_arr), 1)
    if slope < 0.0:
        raise ValueError("fitted Casson viscosity slope is negative")
    return float(max(icpt, 0.0) ** 2) + 0.0, float(slope**2) + 0.0


def extension_parameter(L) -> float:
    """Normalised third invariant ``III_2D / [2 (-II_2D/3)^(3/2)]``: 1 uniaxial, 0 planar or shear, -1 equibiaxial."""
    L_arr = as_real_array(L, "L", shape=(3, 3))
    s = float(np.max(np.abs(L_arr)))
    if s == 0.0:
        raise ValueError("the rate of deformation is zero")
    Ls = L_arr / s
    A = 2.0 * rate_of_deformation(Ls)
    norm_a = float(np.linalg.norm(A))
    if norm_a == 0.0:
        raise ValueError("the rate of deformation is zero")
    i1, i2, i3 = invariants_2d(Ls)
    if abs(i1) > 1e-10 * norm_a:
        raise ValueError("extension_parameter requires an incompressible velocity gradient (tr D = 0)")
    if i2 >= 0.0:
        raise ValueError("the deviatoric rate of deformation is zero")
    return float(np.clip(i3 / (2.0 * (-i2 / 3.0) ** 1.5), -1.0, 1.0)) + 0.0
