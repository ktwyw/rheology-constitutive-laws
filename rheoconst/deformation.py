"""Finite deformation: deformation gradient, Finger and Cauchy-Green tensors, stretches and invariants (Chapter 2).

Conventions
-----------
A material point at ``x'`` in the reference (past) state is at ``x`` in the present state.  The deformation
gradient is ``F[i, j] = d x_i / d x'_j``, so that ``dx = F . dx'``.  The Finger tensor is ``B = F . F^T`` and the
Cauchy-Green tensor ``C = F^T . F``.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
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
    return as_real_array(F, "F", shape=(3, 3))


def _row_norm(v: np.ndarray) -> np.ndarray:
    """Underflow- and overflow-safe Euclidean norm along the last axis."""
    vmax = np.max(np.abs(v), axis=-1)
    safe = np.where(vmax > 0.0, vmax, 1.0)
    return (vmax * np.linalg.norm(v / safe[:, None], axis=-1)) + 0.0


def uniaxial(lam: float) -> np.ndarray:
    """Deformation gradient of volume-preserving uniaxial extension by the ratio ``lam`` along direction 1."""
    lam = as_real_float(lam, "lam", positive=True)
    return np.diag([lam, lam**-0.5, lam**-0.5]) + 0.0


def equibiaxial(lam: float) -> np.ndarray:
    """Deformation gradient of volume-preserving equibiaxial extension by ``lam`` along directions 1 and 2."""
    lam = as_real_float(lam, "lam", positive=True)
    return np.diag([lam, lam, lam**-2.0]) + 0.0


def planar(lam: float) -> np.ndarray:
    """Deformation gradient of planar extension: ``lam`` along 1, ``1/lam`` along 2, direction 3 held."""
    lam = as_real_float(lam, "lam", positive=True)
    return np.diag([lam, 1.0 / lam, 1.0]) + 0.0


def simple_shear(gamma: float) -> np.ndarray:
    """Deformation gradient of simple shear ``x_1 = x'_1 + gamma x'_2`` (flow 1, gradient 2, neutral 3)."""
    gamma = as_real_float(gamma, "gamma")
    F = np.eye(3)
    F[0, 1] = gamma
    return F + 0.0


def rotation(theta: float, axis: int = 2) -> np.ndarray:
    """Rigid rotation by the angle ``theta`` (radians, anticlockwise) about the coordinate axis ``axis``."""
    theta = as_real_float(theta, "theta")
    axis = as_int_param(axis, "axis")
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2")
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    Q = np.eye(3)
    c, s = np.cos(theta), np.sin(theta)
    Q[i, i] = c
    Q[j, j] = c
    Q[i, j] = -s
    Q[j, i] = s
    return Q + 0.0


def torsion_gradient(X, kappa: float, lam: float = 1.0) -> np.ndarray:
    """Deformation gradient at the reference point ``X`` of a rod twisted by ``kappa`` (rad per reference length).

    The rod is also extended by ``lam`` along its axis (direction 3) and contracts laterally by ``lam**-0.5``:
    ``x = c (X cos(phi) - Y sin(phi))``, ``y = c (X sin(phi) + Y cos(phi))``, ``z = lam Z`` with
    ``phi = kappa Z`` and ``c = lam**-0.5``.  The determinant is one everywhere.
    """
    X_arr = as_real_array(X, "X", shape=(3,))
    kappa = as_real_float(kappa, "kappa")
    lam = as_real_float(lam, "lam", positive=True)
    c = lam**-0.5
    phi = kappa * X_arr[2]
    cp, sp = np.cos(phi), np.sin(phi)
    F = np.array(
        [
            [c * cp, -c * sp, -c * kappa * (X_arr[0] * sp + X_arr[1] * cp)],
            [c * sp, c * cp, c * kappa * (X_arr[0] * cp - X_arr[1] * sp)],
            [0.0, 0.0, lam],
        ],
        dtype=float,
    )
    return F + 0.0


def finger(F) -> np.ndarray:
    """Finger tensor ``B = F . F^T``."""
    F = _as_gradient(F)
    return (F @ F.T) + 0.0


def cauchy_green(F) -> np.ndarray:
    """Cauchy-Green tensor ``C = F^T . F``."""
    F = _as_gradient(F)
    return (F.T @ F) + 0.0


def invariants(B) -> tuple[float, float, float]:
    """Invariants ``I = tr B``, ``II = sum of principal 2x2 minors`` and ``III = det B`` of a deformation tensor."""
    B = as_real_array(B, "B", shape=(3, 3))
    with np.errstate(over="ignore"):
        i1 = float(np.trace(B)) + 0.0
        m01 = B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0]
        m12 = B[1, 1] * B[2, 2] - B[1, 2] * B[2, 1]
        m02 = B[0, 0] * B[2, 2] - B[0, 2] * B[2, 0]
        i2 = float(m01 + m12 + m02) + 0.0
        i3 = float(np.linalg.det(B)) + 0.0
    return i1, i2, i3


def stretch(F, n0) -> float | np.ndarray:
    """Ratio of present to past length of material lines that had the direction(s) ``n0`` in the past state."""
    F = _as_gradient(F)
    one = np.ndim(n0) == 1
    nn = _as_normals(n0)
    out = _row_norm(nn @ F.T)
    return float(out[0]) + 0.0 if one else out


def area_ratio(F, n0) -> float | np.ndarray:
    """Ratio of present to past area of material planes that had the unit normal(s) ``n0`` in the past state.

    Nanson's relation: ``da n = det(F) F^-T . n0 da' = cof(F) . n0 da'``.
    """
    F = _as_gradient(F)
    sign, _ = np.linalg.slogdet(F)
    if sign <= 0.0:
        raise ValueError("det(F) must be positive")
    one = np.ndim(n0) == 1
    nn = _as_normals(n0)
    cof_f = np.column_stack([
        np.cross(F[:, 1], F[:, 2]),
        np.cross(F[:, 2], F[:, 0]),
        np.cross(F[:, 0], F[:, 1]),
    ])
    out = _row_norm(nn @ cof_f.T)
    return float(out[0]) + 0.0 if one else out


def polar_decomposition(F, tol: float = 1e-15, max_iter: int = 60):
    """Polar decomposition ``F = R . U = V . R`` by Higham-scaled Newton iteration ``R <- (g R + R^-T / g)/2``.

    Returns ``(R, U, V, history)`` where ``R`` is a rotation, ``U`` and ``V`` are the symmetric right and left
    stretch tensors, and ``history`` lists the norm of the change of ``R`` in each iteration.
    """
    F = _as_gradient(F)
    tol = as_real_float(tol, "tol", non_negative=True)
    max_iter = as_int_param(max_iter, "max_iter", min_value=1)
    sign, _ = np.linalg.slogdet(F)
    if sign <= 0.0:
        raise ValueError("det(F) must be positive")
    R = F.copy()
    history = []
    converged = False
    for _ in range(max_iter):
        Rinv = np.linalg.inv(R)
        nr, nri = float(np.linalg.norm(R)), float(np.linalg.norm(Rinv))
        gamma = (np.sqrt(nri) / np.sqrt(nr)) if max(nr, nri) > 10.0 else 1.0
        R_new = 0.5 * (gamma * R + Rinv.T / gamma)
        change = float(np.linalg.norm(R_new - R))
        history.append(change)
        R = R_new
        if gamma == 1.0 and change <= tol * float(np.linalg.norm(R)):
            converged = True
            break
    if not converged and history[-1] > 1e-10 * float(np.linalg.norm(R)):
        raise RuntimeError("polar_decomposition did not converge within max_iter")
    U = R.T @ F
    V = F @ R.T
    return R + 0.0, (0.5 * (U + U.T)) + 0.0, (0.5 * (V + V.T)) + 0.0, np.array(history, dtype=float) + 0.0


def _eigen_finger_delta(F) -> tuple[np.ndarray, np.ndarray]:
    """Cancellation-free principal squared-stretch offsets ``delta_k = lam_k^2 - 1`` and left principal axes."""
    F = _as_gradient(F)
    sign, _ = np.linalg.slogdet(F)
    if sign <= 0.0:
        raise ValueError("det(F) must be positive")
    dF = F - np.eye(3)
    if float(np.linalg.norm(dF)) < 1e-6:
        eb = dF + dF.T + dF @ dF.T
        delta, vecs, _ = jacobi_eigh(eb)
        return np.maximum(delta, -1.0 + 1e-300) + 0.0, vecs + 0.0
    u_svd, s_svd, _ = np.linalg.svd(F)
    if np.max(np.abs(s_svd - 1.0)) < 0.3:
        R, _, _, _ = polar_decomposition(F)
        dV = F @ R.T - np.eye(3)
        eb = dV + dV.T + dV @ dV.T
        delta, vecs, _ = jacobi_eigh(eb)
        return np.maximum(delta, -1.0 + 1e-300) + 0.0, vecs + 0.0
    order = np.argsort(s_svd)
    s_sorted = s_svd[order]
    vecs = u_svd[:, order]
    if np.linalg.det(vecs) < 0.0:
        vecs[:, 0] = -vecs[:, 0]
    return (s_sorted**2 - 1.0) + 0.0, vecs + 0.0


def principal_stretches(F):
    """Principal stretches (ascending) and their directions in the present state (columns), from ``B``."""
    F = _as_gradient(F)
    sign, _ = np.linalg.slogdet(F)
    if sign <= 0.0:
        raise ValueError("det(F) must be positive")
    u_svd, s_svd, _ = np.linalg.svd(F)
    if np.max(np.abs(s_svd - 1.0)) < 0.3:
        delta, vecs = _eigen_finger_delta(F)
        return np.sqrt(1.0 + delta) + 0.0, vecs
    order = np.argsort(s_svd)
    vecs = u_svd[:, order]
    if np.linalg.det(vecs) < 0.0:
        vecs[:, 0] = -vecs[:, 0]
    return s_svd[order] + 0.0, vecs + 0.0


def shear_principal_stretches(gamma):
    """Largest and smallest principal stretch in simple shear and the angle of the largest from the flow direction.

    ``lam = (sqrt(gamma^2 + 4) +- |gamma|)/2`` and ``tan(2 chi) = 2/gamma`` (``chi in [-pi/4, pi/4]``).
    """
    g = as_real_array(gamma, "gamma")
    ag = np.abs(g)
    root = np.sqrt(ag**2 + 4.0)
    chi = np.where(g == 0.0, 0.25 * np.pi, 0.5 * np.arctan2(2.0 * g, g**2))
    if np.ndim(gamma) == 0:
        return float(0.5 * (root + ag)) + 0.0, float(0.5 * (root - ag)) + 0.0, float(chi) + 0.0
    return (0.5 * (root + ag)) + 0.0, (0.5 * (root - ag)) + 0.0, chi + 0.0


def small_strain(F) -> np.ndarray:
    """Infinitesimal strain tensor, the symmetric part of the displacement gradient ``F - I``."""
    H = _as_gradient(F) - np.eye(3)
    return 0.5 * (H + H.T) + 0.0


def hencky_strain(F) -> np.ndarray:
    """Hencky (logarithmic) strain ``ln(B)/2`` in the present state."""
    F = _as_gradient(F)
    sign, _ = np.linalg.slogdet(F)
    if sign <= 0.0:
        raise ValueError("det(F) must be positive")
    u_svd, s_svd, _ = np.linalg.svd(F)
    if np.max(np.abs(s_svd - 1.0)) < 0.3:
        delta, vecs = _eigen_finger_delta(F)
        return ((vecs * (0.5 * np.log1p(delta))) @ vecs.T) + 0.0
    return ((u_svd * np.log(s_svd)) @ u_svd.T) + 0.0


def isochoric_split(F) -> tuple[float, np.ndarray]:
    """Volume ratio ``J = det F`` and the volume-preserving part ``J**(-1/3) F``."""
    F = _as_gradient(F)
    sign, logdet = np.linalg.slogdet(F)
    if sign <= 0.0:
        raise ValueError("det(F) must be positive")
    if abs(float(logdet)) < 700.0:
        J = float(np.linalg.det(F)) + 0.0
        scale = J ** (-1.0 / 3.0)
    else:
        J = float("inf") if logdet > 0.0 else 0.0
        scale = float(np.exp(-logdet / 3.0))
    return J, (F * scale) + 0.0
