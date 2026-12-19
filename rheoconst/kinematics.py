"""Velocity gradient, rate of deformation, vorticity and the Newtonian liquid (Chapter 5).

Conventions
-----------
``L[i, j] = d v_i / d x_j`` so that ``dv = L . dx``; ``2D = L + L^T`` and ``2W = L - L^T``.  Direction 1 is the flow
direction, 2 the gradient direction and 3 the neutral direction of a shear flow.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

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
    L = np.asarray(L, dtype=float)
    if L.shape != (3, 3):
        raise ValueError("a velocity gradient must have shape (3, 3)")
    return L


def uniaxial(rate: float) -> np.ndarray:
    """Velocity gradient of uniaxial extension at the extension rate ``rate`` along direction 1."""
    return np.diag([rate, -0.5 * rate, -0.5 * rate])


def equibiaxial(rate: float) -> np.ndarray:
    """Velocity gradient of equibiaxial extension at the rate ``rate`` along directions 1 and 2."""
    return np.diag([rate, rate, -2.0 * rate])


def planar(rate: float) -> np.ndarray:
    """Velocity gradient of planar extension: ``rate`` along 1, ``-rate`` along 2, none along 3."""
    return np.diag([rate, -rate, 0.0])


def shear(rate: float) -> np.ndarray:
    """Velocity gradient of simple shear ``v_1 = rate * x_2``."""
    L = np.zeros((3, 3))
    L[0, 1] = rate
    return L


def rotation(omega: float) -> np.ndarray:
    """Velocity gradient of a rigid rotation at the angular velocity ``omega`` about direction 3."""
    L = np.zeros((3, 3))
    L[0, 1], L[1, 0] = -omega, omega
    return L


def mixed(rate: float, alpha: float) -> np.ndarray:
    """Planar flows ``v_1 = rate x_2``, ``v_2 = alpha rate x_1``.

    ``alpha = 1`` is planar extension (with axes at 45 degrees), ``alpha = 0`` simple shear and ``alpha = -1`` a
    rigid rotation.
    """
    L = np.zeros((3, 3))
    L[0, 1], L[1, 0] = rate, alpha * rate
    return L


def eccentric_disks(omega: float, gamma: float) -> np.ndarray:
    """Velocity gradient between eccentric rotating disks: ``v_1 = omega (gamma x_3 - x_2)``, ``v_2 = omega x_1``."""
    L = np.zeros((3, 3))
    L[0, 1], L[0, 2], L[1, 0] = -omega, omega * gamma, omega
    return L


def rate_of_deformation(L) -> np.ndarray:
    """Rate of deformation tensor ``D = (L + L^T)/2``."""
    L = _as_gradient(L)
    return 0.5 * (L + L.T)


def vorticity(L) -> np.ndarray:
    """Vorticity tensor ``W = (L - L^T)/2``."""
    L = _as_gradient(L)
    return 0.5 * (L - L.T)


def invariants_2d(L) -> tuple[float, float, float]:
    """Invariants ``(I, II, III)`` of ``2D``; ``I = 2 div v`` vanishes for an incompressible liquid."""
    A = 2.0 * rate_of_deformation(L)
    i1 = float(np.trace(A))
    return i1, float(0.5 * (i1**2 - np.trace(A @ A))), float(np.linalg.det(A))


def shear_rate(L) -> float:
    """Magnitude of the rate of deformation, ``sqrt((2D : 2D)/2)``; equals the shear rate in simple shear."""
    A = 2.0 * rate_of_deformation(L)
    return float(np.sqrt(0.5 * np.sum(A * A)))


def stretch_rate(L, n):
    """Rate of stretching ``d ln(ds)/dt = n . D . n`` of material lines along the unit vector(s) ``n``."""
    D = rate_of_deformation(L)
    one = np.ndim(n) == 1
    nn = _as_normals(n)
    out = np.einsum("ki,ij,kj->k", nn, D, nn)
    return float(out[0]) if one else out


def newtonian_stress(L, eta: float, p: float = 0.0) -> np.ndarray:
    """Total stress ``-p I + 2 eta D`` of an incompressible Newtonian liquid."""
    return -p * np.eye(3) + 2.0 * eta * rate_of_deformation(L)


def dissipation(L, eta: float) -> float:
    """Rate of viscous dissipation per volume, ``tau : D = 2 eta D : D``."""
    D = rate_of_deformation(L)
    return float(2.0 * eta * np.sum(D * D))


def flow_type(L) -> float:
    """Flow-type parameter ``(|D| - |W|)/(|D| + |W|)``: 1 extension, 0 simple shear, -1 rigid rotation."""
    d = np.linalg.norm(rate_of_deformation(L))
    w = np.linalg.norm(vorticity(L))
    if d + w == 0.0:
        raise ValueError("the velocity gradient is zero")
    return float((d - w) / (d + w))


def expm(A, terms: int = 18) -> np.ndarray:
    """Matrix exponential by scaling, a Taylor series of ``terms`` terms and repeated squaring."""
    A = np.asarray(A, float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not np.all(np.isfinite(A)):
        raise ValueError("A must be a finite square 2D matrix")
    norm = float(np.linalg.norm(A, 1))
    k = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0 else 0
    As = A / 2.0**k
    out = np.eye(A.shape[0])
    term = np.eye(A.shape[0])
    for m in range(1, terms + 1):
        term = term @ As / m
        out = out + term
    for _ in range(k):
        out = out @ out
    return out


def deformation_gradient(L, t: float) -> np.ndarray:
    """Deformation gradient ``F(t) = exp(L t)`` accumulated in a steady homogeneous flow started at ``t = 0``."""
    return expm(_as_gradient(L) * t)


def thread_constant_force(t, force: float, area0: float, eta: float):
    """Cross-section and length ratio of a Newtonian thread pulled by a constant force.

    ``3 eta (-da/dt)/a = force/a`` gives ``a = a0 - force t/(3 eta)``; the length ratio is ``a0/a``.  The thread
    breaks at ``t = 3 eta a0/force``.
    """
    t = np.asarray(t, float)
    a = area0 - force * t / (3.0 * eta)
    if np.any(a <= 0):
        raise ValueError("the thread has broken before the largest time requested")
    return a, area0 / a
