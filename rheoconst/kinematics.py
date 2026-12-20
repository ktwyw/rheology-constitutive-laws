"""Velocity gradient, rate of deformation, vorticity and the Newtonian liquid (Chapter 5).

Conventions
-----------
``L[i, j] = d v_i / d x_j`` so that ``dv = L . dx``; ``2D = L + L^T`` and ``2W = L - L^T``.  Direction 1 is the flow
direction, 2 the gradient direction and 3 the neutral direction of a shear flow.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
from .stress import _as_normals

__all__ = [
    "uniaxial",
    "equibiaxial",
    "planar",
    "shear",
    "rotation",
    "mixed",
    "eccentric_disks",
    "rate_of_deformation",
    "vorticity",
    "invariants_2d",
    "shear_rate",
    "stretch_rate",
    "newtonian_stress",
    "dissipation",
    "flow_type",
    "expm",
    "deformation_gradient",
    "thread_constant_force",
]


def _as_gradient(L) -> np.ndarray:
    return as_real_array(L, "L", shape=(3, 3))


def uniaxial(rate: float) -> np.ndarray:
    """Velocity gradient of uniaxial extension at the extension rate ``rate`` along direction 1."""
    r = as_real_float(rate, "rate")
    return np.diag([r, -0.5 * r, -0.5 * r]) + 0.0


def equibiaxial(rate: float) -> np.ndarray:
    """Velocity gradient of equibiaxial extension at the rate ``rate`` along directions 1 and 2."""
    r = as_real_float(rate, "rate")
    return np.diag([r, r, -2.0 * r]) + 0.0


def planar(rate: float) -> np.ndarray:
    """Velocity gradient of planar extension: ``rate`` along 1, ``-rate`` along 2, none along 3."""
    r = as_real_float(rate, "rate")
    return np.diag([r, -r, 0.0]) + 0.0


def shear(rate: float) -> np.ndarray:
    """Velocity gradient of simple shear ``v_1 = rate * x_2``."""
    r = as_real_float(rate, "rate")
    L = np.zeros((3, 3))
    L[0, 1] = r
    return L + 0.0


def rotation(omega: float) -> np.ndarray:
    """Velocity gradient of a rigid rotation at the angular velocity ``omega`` about direction 3."""
    w = as_real_float(omega, "omega")
    L = np.zeros((3, 3))
    L[0, 1], L[1, 0] = -w, w
    return L + 0.0


def mixed(rate: float, alpha: float) -> np.ndarray:
    """Planar flows ``v_1 = rate x_2``, ``v_2 = alpha rate x_1``.

    ``alpha = 1`` is planar extension (with axes at 45 degrees), ``alpha = 0`` simple shear and ``alpha = -1`` a
    rigid rotation.
    """
    r = as_real_float(rate, "rate")
    a = as_real_float(alpha, "alpha")
    L = np.zeros((3, 3))
    L[0, 1], L[1, 0] = r, a * r
    return L + 0.0


def eccentric_disks(omega: float, gamma: float) -> np.ndarray:
    """Velocity gradient between eccentric rotating disks: ``v_1 = omega (gamma x_3 - x_2)``, ``v_2 = omega x_1``."""
    w = as_real_float(omega, "omega")
    g = as_real_float(gamma, "gamma")
    L = np.zeros((3, 3))
    L[0, 1], L[0, 2], L[1, 0] = -w, w * g, w
    return L + 0.0


def rate_of_deformation(L) -> np.ndarray:
    """Rate of deformation tensor ``D = (L + L^T)/2``."""
    L = _as_gradient(L)
    return 0.5 * (L + L.T) + 0.0


def vorticity(L) -> np.ndarray:
    """Vorticity tensor ``W = (L - L^T)/2``."""
    L = _as_gradient(L)
    return 0.5 * (L - L.T) + 0.0


def invariants_2d(L) -> tuple[float, float, float]:
    """Invariants ``(I, II, III)`` of ``2D``; ``I = 2 div v`` vanishes for an incompressible liquid."""
    A = 2.0 * rate_of_deformation(L)
    i1 = float(np.trace(A)) + 0.0
    m01 = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    m12 = A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]
    m02 = A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0]
    i2 = float(m01 + m12 + m02) + 0.0
    i3 = float(np.linalg.det(A)) + 0.0
    return i1, i2, i3


def shear_rate(L) -> float:
    """Magnitude of the rate of deformation, ``sqrt((2D : 2D)/2)``; equals the shear rate in simple shear."""
    L_arr = _as_gradient(L)
    s = float(np.max(np.abs(L_arr)))
    if s == 0.0:
        return 0.0
    Ls = L_arr / s
    As = Ls + Ls.T
    return float(s * np.sqrt(0.5 * np.sum(As * As))) + 0.0


def stretch_rate(L, n):
    """Rate of stretching ``d ln(ds)/dt = n . D . n`` of material lines along the unit vector(s) ``n``."""
    D = rate_of_deformation(L)
    one = np.ndim(n) == 1
    nn = _as_normals(n)
    out = np.einsum("ki,ij,kj->k", nn, D, nn) + 0.0
    return float(out[0]) + 0.0 if one else out


def newtonian_stress(L, eta: float, p: float = 0.0) -> np.ndarray:
    """Total stress ``-p I + 2 eta D`` of an incompressible Newtonian liquid."""
    eta_val = as_real_float(eta, "eta", non_negative=True)
    p_val = as_real_float(p, "p")
    return (-p_val * np.eye(3) + 2.0 * eta_val * rate_of_deformation(L)) + 0.0


def dissipation(L, eta: float) -> float:
    """Rate of viscous dissipation per volume, ``tau : D = 2 eta D : D``."""
    eta_val = as_real_float(eta, "eta", non_negative=True)
    sr = shear_rate(L)
    with np.errstate(over="ignore"):
        return float(eta_val * sr * sr) + 0.0


def flow_type(L) -> float:
    """Flow-type parameter ``(|D| - |W|)/(|D| + |W|)``: 1 extension, 0 simple shear, -1 rigid rotation."""
    L_arr = _as_gradient(L)
    s = float(np.max(np.abs(L_arr)))
    if s == 0.0:
        raise ValueError("the velocity gradient is zero")
    Ls = L_arr / s
    d = float(np.linalg.norm(0.5 * (Ls + Ls.T)))
    w = float(np.linalg.norm(0.5 * (Ls - Ls.T)))
    return float((d - w) / (d + w)) + 0.0


def expm(A, terms: int = 18) -> np.ndarray:
    """Matrix exponential by scaling, a Taylor series of ``terms`` terms and repeated squaring."""
    A_arr = as_real_array(A, "A", ndim=2, min_size=1)
    if A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError("A must be a finite square 2D matrix")
    terms = as_int_param(terms, "terms", min_value=1)
    norm = float(np.linalg.norm(A_arr, 1))
    k = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0.0 else 0
    As = np.ldexp(A_arr, -k)
    out = np.eye(A_arr.shape[0])
    term = np.eye(A_arr.shape[0])
    for m in range(1, terms + 1):
        term = term @ As / m
        out = out + term
    for _ in range(k):
        out = out @ out
    return np.where(out == 0.0, 0.0, out)


def deformation_gradient(L, t: float) -> np.ndarray:
    """Deformation gradient ``F(t) = exp(L t)`` accumulated in a steady homogeneous flow started at ``t = 0``."""
    t_val = as_real_float(t, "t")
    return expm(_as_gradient(L) * t_val)


def thread_constant_force(t, force: float, area0: float, eta: float):
    """Cross-section and length ratio of a Newtonian thread pulled by a constant force.

    ``3 eta (-da/dt)/a = force/a`` gives ``a = a0 - force t/(3 eta)``; the length ratio is ``a0/a``.  The thread
    breaks at ``t = 3 eta a0/force``.
    """
    t_arr = as_real_array(t, "t", non_negative=True)
    force_val = as_real_float(force, "force")
    area0_val = as_real_float(area0, "area0", positive=True)
    eta_val = as_real_float(eta, "eta", positive=True)
    a = area0_val - force_val * t_arr / (3.0 * eta_val)
    if np.any(a <= 0.0):
        raise ValueError("the thread has broken before the largest time requested")
    a = a + 0.0
    ratio = (area0_val / a) + 0.0
    if np.ndim(t) == 0:
        return float(a) + 0.0, float(ratio) + 0.0
    return a, ratio
