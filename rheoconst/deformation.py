"""Finite deformation: deformation gradient, Finger and Cauchy-Green tensors, stretches and invariants (Chapter 2).

Conventions
-----------
A material point at ``x'`` in the reference (past) state is at ``x`` in the present state.  The deformation
gradient is ``F[i, j] = d x_i / d x'_j``, so that ``dx = F . dx'``.  The Finger tensor is ``B = F . F^T`` and the
Cauchy-Green tensor ``C = F^T . F``.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .stress import jacobi_eigh

__all__ = [
    "uniaxial",
    "equibiaxial",
    "planar",
    "simple_shear",
    "rotation",
    "torsion_gradient",
    "finger",
    "cauchy_green",
    "invariants",
    "stretch",
    "area_ratio",
    "polar_decomposition",
    "principal_stretches",
    "shear_principal_stretches",
    "small_strain",
    "hencky_strain",
    "isochoric_split",
]


def _as_gradient(F) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.shape != (3, 3):
        raise ValueError("a deformation gradient must have shape (3, 3)")
    return F


def uniaxial(lam: float) -> np.ndarray:
    """Deformation gradient of volume-preserving uniaxial extension by the ratio ``lam`` along direction 1."""
    if lam <= 0:
        raise ValueError("the extension ratio must be positive")
    return np.diag([lam, lam**-0.5, lam**-0.5])


def equibiaxial(lam: float) -> np.ndarray:
    """Deformation gradient of volume-preserving equibiaxial extension by ``lam`` along directions 1 and 2."""
    if lam <= 0:
        raise ValueError("the extension ratio must be positive")
    return np.diag([lam, lam, lam**-2.0])


def planar(lam: float) -> np.ndarray:
    """Deformation gradient of planar extension: ``lam`` along 1, ``1/lam`` along 2, direction 3 held."""
    if lam <= 0:
        raise ValueError("the extension ratio must be positive")
    return np.diag([lam, 1.0 / lam, 1.0])


def simple_shear(gamma: float) -> np.ndarray:
    """Deformation gradient of simple shear ``x_1 = x'_1 + gamma x'_2`` (flow 1, gradient 2, neutral 3)."""
    F = np.eye(3)
    F[0, 1] = gamma
    return F


def rotation(theta: float, axis: int = 2) -> np.ndarray:
    """Rigid rotation by the angle ``theta`` (radians, anticlockwise) about the coordinate axis ``axis``."""
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    Q = np.eye(3)
    c, s = np.cos(theta), np.sin(theta)
    Q[i, i] = c
    Q[j, j] = c
    Q[i, j] = -s
    Q[j, i] = s
    return Q


def torsion_gradient(X, kappa: float, lam: float = 1.0) -> np.ndarray:
    """Deformation gradient at the reference point ``X`` of a rod twisted by ``kappa`` (rad per reference length).

    The rod is also extended by ``lam`` along its axis (direction 3) and contracts laterally by ``lam**-0.5``:
    ``x = c (X cos(phi) - Y sin(phi))``, ``y = c (X sin(phi) + Y cos(phi))``, ``z = lam Z`` with
    ``phi = kappa Z`` and ``c = lam**-0.5``.  The determinant is one everywhere.
    """
    X = np.asarray(X, float)
    c = lam**-0.5
    phi = kappa * X[2]
    cp, sp = np.cos(phi), np.sin(phi)
    return np.array(
        [
            [c * cp, -c * sp, -c * kappa * (X[0] * sp + X[1] * cp)],
            [c * sp, c * cp, c * kappa * (X[0] * cp - X[1] * sp)],
            [0.0, 0.0, lam],
        ]
    )


def finger(F) -> np.ndarray:
    """Finger tensor ``B = F . F^T``."""
    F = _as_gradient(F)
    return F @ F.T


def cauchy_green(F) -> np.ndarray:
    """Cauchy-Green tensor ``C = F^T . F``."""
    F = _as_gradient(F)
    return F.T @ F


def invariants(B) -> tuple[float, float, float]:
    """Invariants ``I = tr B``, ``II = (I^2 - tr B^2)/2`` and ``III = det B`` of a deformation tensor."""
    B = np.asarray(B, float)
    i1 = float(np.trace(B))
    return i1, float(0.5 * (i1**2 - np.trace(B @ B))), float(np.linalg.det(B))


def stretch(F, n0) -> np.ndarray:
    """Ratio of present to past length of material lines that had the direction(s) ``n0`` in the past state."""
    F = _as_gradient(F)
    n0 = np.atleast_2d(np.asarray(n0, float))
    n0 = n0 / np.linalg.norm(n0, axis=1, keepdims=True)
    out = np.linalg.norm(n0 @ F.T, axis=1)
    return out[0] if out.size == 1 else out


def area_ratio(F, n0) -> np.ndarray:
    """Ratio of present to past area of material planes that had the unit normal(s) ``n0`` in the past state.

    Nanson's relation: ``da n = det(F) F^-T . n0 da'``.
    """
    F = _as_gradient(F)
    n0 = np.atleast_2d(np.asarray(n0, float))
    n0 = n0 / np.linalg.norm(n0, axis=1, keepdims=True)
    out = abs(np.linalg.det(F)) * np.linalg.norm(n0 @ np.linalg.inv(F), axis=1)
    return out[0] if out.size == 1 else out


def polar_decomposition(F, tol: float = 1e-15, max_iter: int = 60):
    """Polar decomposition ``F = R . U = V . R`` by Newton's iteration ``R <- (R + R^-T)/2``.

    Returns ``(R, U, V, history)`` where ``R`` is a rotation, ``U`` and ``V`` are the symmetric right and left
    stretch tensors, and ``history`` lists the norm of the change of ``R`` in each iteration.
    """
    F = _as_gradient(F)
    if np.linalg.det(F) <= 0:
        raise ValueError("det(F) must be positive")
    R = F.copy()
    history = []
    for _ in range(max_iter):
        R_new = 0.5 * (R + np.linalg.inv(R).T)
        change = float(np.linalg.norm(R_new - R))
        history.append(change)
        R = R_new
        if change <= tol * np.linalg.norm(R):
            break
    U = R.T @ F
    V = F @ R.T
    return R, 0.5 * (U + U.T), 0.5 * (V + V.T), np.array(history)


def principal_stretches(F):
    """Principal stretches (ascending) and their directions in the present state (columns), from ``B``."""
    vals, vecs, _ = jacobi_eigh(finger(F))
    return np.sqrt(vals), vecs


def shear_principal_stretches(gamma):
    """Largest and smallest principal stretch in simple shear and the angle of the largest from the flow direction.

    ``lam = (sqrt(gamma^2 + 4) +- gamma)/2`` and ``tan(2 chi) = 2/gamma``.
    """
    gamma = np.asarray(gamma, float)
    root = np.sqrt(gamma**2 + 4.0)
    return 0.5 * (root + gamma), 0.5 * (root - gamma), 0.5 * np.arctan2(2.0, gamma)


def small_strain(F) -> np.ndarray:
    """Infinitesimal strain tensor, the symmetric part of the displacement gradient ``F - I``."""
    H = _as_gradient(F) - np.eye(3)
    return 0.5 * (H + H.T)


def hencky_strain(F) -> np.ndarray:
    """Hencky (logarithmic) strain ``ln(B)/2`` in the present state."""
    vals, vecs, _ = jacobi_eigh(finger(F))
    return (vecs * (0.5 * np.log(vals))) @ vecs.T


def isochoric_split(F) -> tuple[float, np.ndarray]:
    """Volume ratio ``J = det F`` and the volume-preserving part ``J**(-1/3) F``."""
    F = _as_gradient(F)
    J = float(np.linalg.det(F))
    if J <= 0:
        raise ValueError("det(F) must be positive")
    return J, F * J ** (-1.0 / 3.0)
