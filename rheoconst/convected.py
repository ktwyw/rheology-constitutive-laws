"""Convected derivatives, the second-order fluid and the upper-convected Maxwell model (Chapter 13).

The velocity gradient is ``L[i, j] = dv_i/dx_j`` as in Chapter 5, so that a material line element obeys
``dx/dt = L x`` and the deformation gradient ``dF/dt = L F``.  Stresses are extra stresses; flows are homogeneous.
Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .kinematics import rate_of_deformation
from .lve import _phi0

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
    if t.ndim != 1 or t.size < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0.0):
        raise ValueError("t must be a strictly increasing 1D array of at least 2 finite times")
    eta0, lam = np.atleast_1d(np.asarray(eta0, float)), np.atleast_1d(np.asarray(lam, float))
    if (
        eta0.ndim != 1
        or eta0.shape != lam.shape
        or eta0.size == 0
        or not (np.all(np.isfinite(eta0)) and np.all(np.isfinite(lam)))
        or np.any(lam <= 0.0)
        or np.any(eta0 < 0.0)
    ):
        raise ValueError("eta0 and lam must be non-empty 1D arrays of equal length with lam > 0 and eta0 >= 0")
    if callable(velocity_gradient):
        grad = velocity_gradient
    else:
        L_const = _sym(velocity_gradient)

        def grad(_t):
            return L_const

    tau = np.zeros((eta0.size, 3, 3)) if tau0 is None else np.array(tau0, float).reshape(eta0.size, 3, 3)
    out = np.zeros((t.size, 3, 3))
    out[0] = tau.sum(axis=0)

    for i in range(1, t.size):
        t0, h_step = float(t[i - 1]), float(t[i] - t[i - 1])
        l_mid = float(np.linalg.norm(grad(t0 + 0.5 * h_step)))
        for k in range(eta0.size):
            if eta0[k] == 0.0 and not np.any(tau[k]):
                continue
            # Per-mode stability substepping so stiff fast modes never blow up while slow modes use n_sub == 1
            n_sub = max(1, int(np.ceil(max(h_step / lam[k], h_step * l_mid))))
            hs = h_step / n_sub
            yk = tau[k]
            for s_idx in range(n_sub):
                ts = t0 + s_idx * hs
                k1 = rate_function(yk, grad(ts), eta0[k], lam[k])
                l_half = grad(ts + 0.5 * hs)
                k2 = rate_function(yk + 0.5 * hs * k1, l_half, eta0[k], lam[k])
                k3 = rate_function(yk + 0.5 * hs * k2, l_half, eta0[k], lam[k])
                k4 = rate_function(yk + hs * k3, grad(ts + hs), eta0[k], lam[k])
                yk = yk + hs / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            tau[k] = yk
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


def ucm_startup_uniaxial(t, rate, eta0: float, lam: float):
    """Uniaxial stress growth coefficient ``(tau11 - tau22)/rate`` of a UCM mode after start-up from rest (any rate)."""
    scalar = np.ndim(t) == 0 and np.ndim(rate) == 0
    u = np.asarray(t, float) / lam
    r = np.asarray(rate, float)
    g1 = u * _phi0((1.0 - 2.0 * lam * r) * u)
    g2 = u * _phi0((1.0 + lam * r) * u)
    out = 2.0 * eta0 * g1 + eta0 * g2
    return float(out) if scalar else out


def ucm_steady_stress(L, eta0: float, lam: float) -> np.ndarray:
    """Steady stress of a UCM mode in a homogeneous flow, from ``tau - lam (L tau + tau L^T) = 2 eta0 D``.

    Returns ``nan`` if the relaxation-convection operator is unstable (eigenvalues with non-positive real part) or
    the conformation tensor ``I + (lam/eta0) tau`` is not positive definite.
    """
    L = _sym(L)
    if lam <= 0.0 or eta0 < 0.0:
        raise ValueError("require lam > 0 and eta0 >= 0")
    eye = np.eye(3)
    M = np.eye(9) - lam * (np.kron(L, eye) + np.kron(eye, L))
    if np.linalg.eigvals(M).real.min() <= 1e-12:
        return np.full((3, 3), np.nan)
    tau = np.linalg.solve(M, (2.0 * eta0 * rate_of_deformation(L)).ravel()).reshape(3, 3)
    tau = 0.5 * (tau + tau.T)
    if eta0 > 0.0 and np.linalg.eigvalsh(eye + (lam / eta0) * tau).min() <= 0.0:
        return np.full((3, 3), np.nan)
    return tau


def material_functions_shear(tau, rate: float) -> tuple[float, float, float]:
    """Viscosity and normal stress coefficients ``(eta, psi1, psi2)`` from a stress tensor in simple shear."""
    tau = _sym(tau)
    return float(tau[0, 1] / rate), float((tau[0, 0] - tau[1, 1]) / rate**2), float((tau[1, 1] - tau[2, 2]) / rate**2)
