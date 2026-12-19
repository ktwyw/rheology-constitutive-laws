"""Viscoplastic (yield-stress) liquids: Bingham, Herschel-Bulkley and Casson models and their tube flow (Chapter 7).

Flow curves are given as ``stress(rate)`` for ``rate >= 0`` and as the inverse ``rate(stress)``, which is zero
below the yield stress.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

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
    return tau_y + eta_p * np.asarray(rate, float)


def bingham_rate(tau, tau_y: float, eta_p: float):
    """Shear rate of the Bingham model, zero for ``tau <= tau_y``."""
    return np.maximum(np.asarray(tau, float) - tau_y, 0.0) / eta_p


def herschel_bulkley_stress(rate, tau_y: float, m: float, n: float):
    """Herschel-Bulkley flow curve ``tau = tau_y + m rate**n``."""
    return tau_y + m * np.asarray(rate, float) ** n


def herschel_bulkley_rate(tau, tau_y: float, m: float, n: float):
    """Shear rate of the Herschel-Bulkley model, zero for ``tau <= tau_y``."""
    return (np.maximum(np.asarray(tau, float) - tau_y, 0.0) / m) ** (1.0 / n)


def casson_stress(rate, tau_y: float, eta_c: float):
    """Casson flow curve ``sqrt(tau) = sqrt(tau_y) + sqrt(eta_c rate)``."""
    return (np.sqrt(tau_y) + np.sqrt(eta_c * np.asarray(rate, float))) ** 2


def casson_rate(tau, tau_y: float, eta_c: float):
    """Shear rate of the Casson model, zero for ``tau <= tau_y``."""
    return np.maximum(np.sqrt(np.asarray(tau, float)) - np.sqrt(tau_y), 0.0) ** 2 / eta_c


def papanastasiou_stress(rate, tau_y: float, m: float, n: float, a: float):
    """Regularised Herschel-Bulkley curve ``tau = tau_y (1 - exp(-a rate)) + m rate**n`` (no yield surface)."""
    rate = np.asarray(rate, float)
    return tau_y * (-np.expm1(-a * rate)) + m * rate**n


def biviscous_stress(rate, tau_y: float, eta_p: float, eta_r: float):
    """Two-viscosity model: ``eta_r rate`` below the critical rate ``tau_y/(eta_r - eta_p)``, Bingham above it."""
    rate = np.asarray(rate, float)
    return np.where(rate < tau_y / (eta_r - eta_p), eta_r * rate, tau_y + eta_p * rate)


def stress_tensor(L, stress_function) -> np.ndarray:
    """Extra stress ``(tau(rate)/rate) 2D`` of a viscoplastic liquid that is flowing at the velocity gradient ``L``."""
    rate = shear_rate(L)
    if rate == 0.0:
        return np.zeros((3, 3))
    return float(stress_function(rate)) / rate * 2.0 * rate_of_deformation(L)


def von_mises(T) -> float:
    """Magnitude ``sqrt(tau' : tau' / 2)`` of the deviatoric part of a stress tensor (the von Mises measure)."""
    T = np.asarray(T, float)
    dev = T - np.trace(T) / 3.0 * np.eye(3)
    return float(np.sqrt(0.5 * np.sum(dev * dev)))


def plug_radius(tau_w: float, tau_y: float, R: float) -> float:
    """Radius of the unyielded plug in tube flow, ``R tau_y/tau_w`` (the whole tube if ``tau_w <= tau_y``)."""
    return R * min(1.0, tau_y / tau_w)


def buckingham_reiner(tau_w, R: float, tau_y: float, eta_p: float):
    """Flow rate of a Bingham liquid in a tube, ``(pi R^3 tau_w / 4 eta_p)(1 - 4 x/3 + x^4/3)``, ``x = tau_y/tau_w``."""
    tau_w = np.asarray(tau_w, float)
    x = np.minimum(tau_y / tau_w, 1.0)
    return np.pi * R**3 * tau_w / (4.0 * eta_p) * (1.0 - 4.0 * x / 3.0 + x**4 / 3.0)


def tube_herschel_bulkley(tau_w, R: float, tau_y: float, m: float, n: float):
    """Closed-form flow rate of a Herschel-Bulkley liquid in a tube (zero for ``tau_w <= tau_y``)."""
    tau_w = np.asarray(tau_w, float)
    d = np.maximum(tau_w - tau_y, 0.0)
    bracket = d**2 / (3.0 * n + 1.0) + 2.0 * tau_y * d / (2.0 * n + 1.0) + tau_y**2 / (n + 1.0)
    return np.pi * R**3 * n * d ** (1.0 + 1.0 / n) / (m ** (1.0 / n) * tau_w**3) * bracket


def tube_flow_rate(tau_w: float, R: float, rate_function, tau_y: float, order: int = 60) -> float:
    """Flow rate in a tube, ``(pi R^3/tau_w^3) int_{tau_y}^{tau_w} tau^2 rate(tau) d tau``, for any yield-stress model."""
    if tau_w <= tau_y:
        return 0.0
    tau, w = gauss_nodes(tau_y, tau_w, order)
    return float(np.pi * R**3 / tau_w**3 * np.sum(w * tau**2 * rate_function(tau)))


def tube_velocity_bingham(r, tau_w: float, R: float, tau_y: float, eta_p: float) -> np.ndarray:
    """Velocity profile of a Bingham liquid in a tube, with the plug for ``r <= R tau_y/tau_w``."""
    r = np.asarray(r, float)
    rp = plug_radius(tau_w, tau_y, R)
    rr = np.maximum(r, rp)
    return tau_w * R / (2.0 * eta_p) * (1.0 - (rr / R) ** 2) - tau_y * R / eta_p * (1.0 - rr / R)


def bottle_wall_stress(rho: float, g: float, H: float, D: float, L: float) -> float:
    """Wall shear stress in the neck (diameter ``D``, length ``L``) of an inverted bottle under the head ``H``."""
    return rho * g * H * D / (4.0 * L)


def sag_thickness(tau_y: float, rho: float, g: float, angle: float = np.pi / 2) -> float:
    """Largest thickness of a layer that stays on a wall inclined at ``angle`` to the horizontal."""
    return tau_y / (rho * g * np.sin(angle))


def fit_bingham(rate, stress) -> tuple[float, float]:
    """Least-squares Bingham constants ``(tau_y, eta_p)`` from flow-curve data (linear fit of stress on rate)."""
    eta_p, tau_y = np.polyfit(np.asarray(rate, float), np.asarray(stress, float), 1)
    return float(tau_y), float(eta_p)


def fit_casson(rate, stress) -> tuple[float, float]:
    """Least-squares Casson constants ``(tau_y, eta_c)`` from a linear fit of ``sqrt(stress)`` on ``sqrt(rate)``."""
    slope, icpt = np.polyfit(np.sqrt(np.asarray(rate, float)), np.sqrt(np.asarray(stress, float)), 1)
    return float(icpt**2), float(slope**2)


def extension_parameter(L) -> float:
    """Normalised third invariant ``III_2D / [2 (-II_2D/3)^(3/2)]``: 1 uniaxial, 0 planar or shear, -1 equibiaxial."""
    _, i2, i3 = invariants_2d(L)
    if i2 == 0.0:
        raise ValueError("the rate of deformation is zero")
    return float(i3 / (2.0 * (-i2 / 3.0) ** 1.5))
