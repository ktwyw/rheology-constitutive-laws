"""Finite deformation: deformation gradient, Finger and Cauchy-Green tensors, stretches and invariants (Chapter 2).

Conventions
-----------
A material point at ``x'`` in the reference (past) state is at ``x`` in the present state.  The deformation
gradient is ``F[i, j] = d x_i / d x'_j``, so that ``dx = F . dx'``.  The Finger tensor is ``B = F . F^T`` and the
Cauchy-Green tensor ``C = F^T . F``.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .stress import _as_normals, jacobi_eigh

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


def _check_positive_scalar(val: float, msg: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not (np.isfinite(val) and val > 0.0):
        raise ValueError(msg)
    return float(val)


def uniaxial(lam: float) -> np.ndarray:
    """Deformation gradient of volume-preserving uniaxial extension by the ratio ``lam`` along direction 1."""
    lam = _check_positive_scalar(lam, "the extension ratio must be positive")
    return np.diag([lam, lam**-0.5, lam**-0.5])


def equibiaxial(lam: float) -> np.ndarray:
    """Deformation gradient of volume-preserving equibiaxial extension by ``lam`` along directions 1 and 2."""
    lam = _check_positive_scalar(lam, "the extension ratio must be positive")
    return np.diag([lam, lam, lam**-2.0])


def planar(lam: float) -> np.ndarray:
    """Deformation gradient of planar extension: ``lam`` along 1, ``1/lam`` along 2, direction 3 held."""
    lam = _check_positive_scalar(lam, "the extension ratio must be positive")
    return np.diag([lam, 1.0 / lam, 1.0])


def simple_shear(gamma: float) -> np.ndarray:
    """Deformation gradient of simple shear ``x_1 = x'_1 + gamma x'_2`` (flow 1, gradient 2, neutral 3)."""
    if isinstance(gamma, (bool, np.bool_)) or not np.isfinite(gamma):
        raise ValueError("gamma must be finite")
    F = np.eye(3)
    F[0, 1] = float(gamma)
    return F


def rotation(theta: float, axis: int = 2) -> np.ndarray:
    """Rigid rotation by the angle ``theta`` (radians, anticlockwise) about the coordinate axis ``axis``."""
    if isinstance(axis, (bool, np.bool_)) or axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2")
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
    if X.shape != (3,) or not np.all(np.isfinite(X)):
        raise ValueError("X must be a finite 3-component vector")
    lam = _check_positive_scalar(lam, "the extension ratio lam must be positive")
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
    if B.shape != (3, 3):
        raise ValueError("a deformation tensor must have shape (3, 3)")
    i1 = float(np.trace(B))
    return i1, float(0.5 * (i1**2 - np.trace(B @ B))), float(np.linalg.det(B))


def stretch(F, n0) -> np.ndarray:
    """Ratio of present to past length of material lines that had the direction(s) ``n0`` in the past state."""
    F = _as_gradient(F)
    one = np.ndim(n0) == 1
    nn = _as_normals(n0)
    out = np.linalg.norm(nn @ F.T, axis=1)
    return float(out[0]) if one else out


def area_ratio(F, n0) -> np.ndarray:
    """Ratio of present to past area of material planes that had the unit normal(s) ``n0`` in the past state.

    Nanson's relation: ``da n = det(F) F^-T . n0 da'``.
    """
    F = _as_gradient(F)
    one = np.ndim(n0) == 1
    nn = _as_normals(n0)
    out = abs(np.linalg.det(F)) * np.linalg.norm(nn @ np.linalg.inv(F), axis=1)
    return float(out[0]) if one else out


def polar_decomposition(F, tol: float = 1e-15, max_iter: int = 60):
    """Polar decomposition ``F = R . U = V . R`` by Higham-scaled Newton iteration ``R <- (g R + R^-T / g)/2``.

    Returns ``(R, U, V, history)`` where ``R`` is a rotation, ``U`` and ``V`` are the symmetric right and left
    stretch tensors, and ``history`` lists the norm of the change of ``R`` in each iteration.
    """
    F = _as_gradient(F)
    if np.linalg.det(F) <= 0:
        raise ValueError("det(F) must be positive")
    R = F.copy()
    history = []
    converged = False
    for _ in range(max_iter):
        Rinv = np.linalg.inv(R)
        nr, nri = float(np.linalg.norm(R)), float(np.linalg.norm(Rinv))
        gamma = np.sqrt(nri / nr) if max(nr, nri) > 10.0 else 1.0
        R_new = 0.5 * (gamma * R + Rinv.T / gamma)
        change = float(np.linalg.norm(R_new - R))
        history.append(change)
        R = R_new
        if gamma == 1.0 and change <= tol * np.linalg.norm(R):
            converged = True
            break
    if not converged and history[-1] > 1e-10 * np.linalg.norm(R):
        raise RuntimeError("polar_decomposition did not converge within max_iter")
    U = R.T @ F
    V = F @ R.T
    return R, 0.5 * (U + U.T), 0.5 * (V + V.T), np.array(history)


def _eigen_finger_delta(F) -> tuple[np.ndarray, np.ndarray]:
    """Cancellation-free principal squared-stretch offsets ``delta_k = lam_k^2 - 1`` and left principal axes."""
    F = _as_gradient(F)
    if np.linalg.det(F) <= 0.0:
        raise ValueError("det(F) must be positive")
    dF = F - np.eye(3)
    if np.linalg.norm(dF) < 0.5:
        eb = dF + dF.T + dF @ dF.T
        delta, vecs, _ = jacobi_eigh(eb)
        return np.maximum(delta, -1.0 + 1e-300), vecs
    # For large or ill-conditioned stretches, SVD avoids squaring condition number in F @ F.T
    u_svd, s_svd, _ = np.linalg.svd(F)
    order = np.argsort(s_svd)
    s_sorted = s_svd[order]
    vecs = u_svd[:, order]
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] = -vecs[:, 0]
    return s_sorted**2 - 1.0, vecs


def principal_stretches(F):
    """Principal stretches (ascending) and their directions in the present state (columns), from ``B``."""
    delta, vecs = _eigen_finger_delta(F)
    return np.sqrt(1.0 + delta), vecs


def shear_principal_stretches(gamma):
    """Largest and smallest principal stretch in simple shear and the angle of the largest from the flow direction.

    ``lam = (sqrt(gamma^2 + 4) +- |gamma|)/2`` and ``tan(2 chi) = 2/gamma`` (``chi in [-pi/4, pi/4]``).
    """
    g = np.asarray(gamma, float)
    ag = np.abs(g)
    root = np.sqrt(ag**2 + 4.0)
    chi = np.where(g == 0.0, 0.25 * np.pi, 0.5 * np.arctan2(2.0 * g, g**2))
    if np.ndim(gamma) == 0:
        return float(0.5 * (root + ag)), float(0.5 * (root - ag)), float(chi)
    return 0.5 * (root + ag), 0.5 * (root - ag), chi


def small_strain(F) -> np.ndarray:
    """Infinitesimal strain tensor, the symmetric part of the displacement gradient ``F - I``."""
    H = _as_gradient(F) - np.eye(3)
    return 0.5 * (H + H.T)


def hencky_strain(F) -> np.ndarray:
    """Hencky (logarithmic) strain ``ln(B)/2`` in the present state."""
    F = _as_gradient(F)
    if np.linalg.det(F) <= 0.0:
        raise ValueError("det(F) must be positive")
    if np.linalg.norm(F - np.eye(3)) < 0.5:
        delta, vecs = _eigen_finger_delta(F)
        return (vecs * (0.5 * np.log1p(delta))) @ vecs.T
    u_svd, s_svd, _ = np.linalg.svd(F)
    return (u_svd * np.log(s_svd)) @ u_svd.T


def isochoric_split(F) -> tuple[float, np.ndarray]:
    """Volume ratio ``J = det F`` and the volume-preserving part ``J**(-1/3) F``."""
    F = _as_gradient(F)
    J = float(np.linalg.det(F))
    if J <= 0:
        raise ValueError("det(F) must be positive")
    return J, F * J ** (-1.0 / 3.0)
