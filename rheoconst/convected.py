"""Convected derivatives, the second-order fluid and the upper-convected Maxwell model (Chapter 13).

The velocity gradient is ``L[i, j] = dv_i/dx_j`` as in Chapter 5, so that a material line element obeys
``dx/dt = L x`` and the deformation gradient ``dF/dt = L F``.  Stresses are extra stresses; flows are homogeneous.
Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .kinematics import rate_of_deformation

__all__ = [
    "upper_convected",
    "lower_convected",
    "second_order_stress",
    "cef_stress",
    "second_order_extension",
    "ucm_rate",
    "lcm_rate",
    "integrate_stress",
    "ucm_startup_shear",
    "ucm_cessation_shear",
    "ucm_steady_uniaxial",
    "ucm_startup_uniaxial",
    "ucm_steady_stress",
    "material_functions_shear",
]


def _sym(A) -> np.ndarray:
    A = np.asarray(A, float)
    if A.shape != (3, 3):
        raise ValueError("tensors must have shape (3, 3)")
    return A


def upper_convected(A, L, dA_dt=None) -> np.ndarray:
    """Upper-convected derivative ``dA/dt - L A - A L^T`` of a tensor in a homogeneous flow."""
    A, L = _sym(A), _sym(L)
    rate = np.zeros((3, 3)) if dA_dt is None else _sym(dA_dt)
    return rate - L @ A - A @ L.T


def lower_convected(A, L, dA_dt=None) -> np.ndarray:
    """Lower-convected derivative ``dA/dt + L^T A + A L``."""
    A, L = _sym(A), _sym(L)
    rate = np.zeros((3, 3)) if dA_dt is None else _sym(dA_dt)
    return rate + L.T @ A + A @ L


def second_order_stress(L, eta0: float, psi1: float, psi2: float) -> np.ndarray:
    """Extra stress of the second-order fluid in a steady homogeneous flow.

    ``tau = 2 eta0 D - psi1 D_uc + 4 psi2 D.D`` with ``D_uc`` the upper-convected derivative of ``D``.
    """
    D = rate_of_deformation(L)
    return 2.0 * eta0 * D - psi1 * upper_convected(D, L) + 4.0 * psi2 * D @ D


def cef_stress(L, viscosity, psi1, psi2) -> np.ndarray:
    """Criminale-Ericksen-Filbey stress: the second-order form with coefficients that depend on the shear rate.

    ``viscosity``, ``psi1`` and ``psi2`` are functions of the shear rate ``sqrt(2 D:D)``.
    """
    D = rate_of_deformation(L)
    rate = float(np.sqrt(2.0 * np.sum(D * D)))
    return second_order_stress(L, viscosity(rate), psi1(rate), psi2(rate))


def second_order_extension(rate, eta0: float, psi1: float, psi2: float, m: float = -0.5):
    """Stress differences ``(tau11 - tau33, tau22 - tau33)`` of the second-order fluid in a steady extensional flow.

    The rates of extension along 1, 2, 3 are ``rate``, ``m rate`` and ``-(1 + m) rate``: ``m = -1/2`` is uniaxial,
    ``m = 1`` equibiaxial and ``m = 0`` planar extension.
    """
    rate = np.asarray(rate, float)
    d = np.array([1.0, m, -(1.0 + m)])
    tau = [2.0 * eta0 * di * rate + (2.0 * psi1 + 4.0 * psi2) * di**2 * rate**2 for di in d]
    return tau[0] - tau[2], tau[1] - tau[2]


def ucm_rate(tau, L, eta0: float, lam: float) -> np.ndarray:
    """Time derivative of the stress of an upper-convected Maxwell mode: ``L tau + tau L^T - (tau - 2 eta0 D)/lam``."""
    tau, L = _sym(tau), _sym(L)
    return L @ tau + tau @ L.T - (tau - 2.0 * eta0 * rate_of_deformation(L)) / lam


def lcm_rate(tau, L, eta0: float, lam: float) -> np.ndarray:
    """Time derivative of the stress of a lower-convected Maxwell mode: ``-L^T tau - tau L - (tau - 2 eta0 D)/lam``."""
    tau, L = _sym(tau), _sym(L)
    return -L.T @ tau - tau @ L - (tau - 2.0 * eta0 * rate_of_deformation(L)) / lam


def integrate_stress(rate_function, velocity_gradient, t, eta0, lam, tau0=None) -> np.ndarray:
    """Integrate one or several Maxwell-type modes through a homogeneous flow with the classical Runge-Kutta method.

    ``rate_function(tau, L, eta0, lam)`` is :func:`ucm_rate` or another model of the same signature;
    ``velocity_gradient`` is a 3 x 3 array or a function of time; ``t`` an increasing array of times;
    ``eta0`` and ``lam`` scalars or arrays with one entry per mode.  Returns the total stress, shape ``(len(t), 3, 3)``.
    """
    t = np.asarray(t, float)
    eta0, lam = np.atleast_1d(np.asarray(eta0, float)), np.atleast_1d(np.asarray(lam, float))
    if callable(velocity_gradient):
        grad = velocity_gradient
    else:
        L_const = np.asarray(velocity_gradient, float)

        def grad(_t):
            return L_const

    tau = np.zeros((eta0.size, 3, 3)) if tau0 is None else np.array(tau0, float).reshape(eta0.size, 3, 3)
    out = np.zeros((t.size, 3, 3))
    out[0] = tau.sum(axis=0)

    def f(tt, y):
        L = grad(tt)
        return np.array([rate_function(y[k], L, eta0[k], lam[k]) for k in range(eta0.size)])

    for i in range(1, t.size):
        h = t[i] - t[i - 1]
        k1 = f(t[i - 1], tau)
        k2 = f(t[i - 1] + 0.5 * h, tau + 0.5 * h * k1)
        k3 = f(t[i - 1] + 0.5 * h, tau + 0.5 * h * k2)
        k4 = f(t[i], tau + h * k3)
        tau = tau + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i] = tau.sum(axis=0)
    return out


def ucm_startup_shear(t, rate: float, eta0: float, lam: float):
    """Shear stress and first normal stress difference of a UCM mode after start-up of steady shear from rest."""
    x = np.asarray(t, float) / lam
    return eta0 * rate * (-np.expm1(-x)), 2.0 * eta0 * lam * rate**2 * (1.0 - np.exp(-x) * (1.0 + x))


def ucm_cessation_shear(t, rate: float, eta0: float, lam: float):
    """Shear stress and first normal stress difference of a UCM mode after cessation of steady shear."""
    e = np.exp(-np.asarray(t, float) / lam)
    return eta0 * rate * e, 2.0 * eta0 * lam * rate**2 * e


def ucm_steady_uniaxial(rate, eta0: float, lam: float):
    """Steady uniaxial extensional viscosity of a UCM mode, ``2 eta0/(1 - 2 lam rate) + eta0/(1 + lam rate)``.

    It exists only for ``-1 < lam rate < 1/2``; outside this range ``nan`` is returned.
    """
    x = lam * np.asarray(rate, float)
    ok = (x > -1.0) & (x < 0.5)
    xs = np.where(ok, x, 0.0)
    return np.where(ok, 2.0 * eta0 / (1.0 - 2.0 * xs) + eta0 / (1.0 + xs), np.nan)


def ucm_startup_uniaxial(t, rate: float, eta0: float, lam: float):
    """Uniaxial stress growth coefficient ``(tau11 - tau22)/rate`` of a UCM mode after start-up from rest (any rate)."""
    t = np.asarray(t, float)
    a, b = 1.0 - 2.0 * lam * rate, 1.0 + lam * rate
    # eta0 (1 - exp(-a t/lam))/a, written so that a = 0 is covered
    with np.errstate(divide="ignore", invalid="ignore"):
        g1 = np.where(abs(a) > 1e-12, -np.expm1(-a * t / lam) / (a if abs(a) > 1e-12 else 1.0), t / lam)
        g2 = np.where(abs(b) > 1e-12, -np.expm1(-b * t / lam) / (b if abs(b) > 1e-12 else 1.0), t / lam)
    return 2.0 * eta0 * g1 + eta0 * g2


def ucm_steady_stress(L, eta0: float, lam: float) -> np.ndarray:
    """Steady stress of a UCM mode in a homogeneous flow, from the linear system ``tau - lam (L tau + tau L^T) = 2 eta0 D``."""
    L = _sym(L)
    eye = np.eye(3)
    M = np.eye(9) - lam * (np.kron(L, eye) + np.kron(eye, L))
    return np.linalg.solve(M, (2.0 * eta0 * rate_of_deformation(L)).ravel()).reshape(3, 3)


def material_functions_shear(tau, rate: float) -> tuple[float, float, float]:
    """Viscosity and normal stress coefficients ``(eta, psi1, psi2)`` from a stress tensor in simple shear."""
    tau = _sym(tau)
    return float(tau[0, 1] / rate), float((tau[0, 0] - tau[1, 1]) / rate**2), float((tau[1, 1] - tau[2, 2]) / rate**2)
