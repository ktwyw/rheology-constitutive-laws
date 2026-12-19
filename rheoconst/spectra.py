"""Fitting a discrete relaxation spectrum to dynamic moduli (Chapter 11).

The data are storage and loss moduli at ``M`` frequencies.  With the relaxation times fixed the model is linear in
the mode moduli; the fit minimises the sum of squared *relative* deviations.  Plain, non-negative and regularised
least squares are provided, and a Levenberg-Marquardt fit in which the relaxation times are adjusted as well.
Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .lve import _maxwell_kernels
from .matfunc import dynamic_moduli

__all__ = [
    "kernel_matrix",
    "relative_system",
    "condition_number",
    "fit_linear",
    "nnls",
    "fit_nonnegative",
    "second_difference",
    "fit_regularised",
    "l_curve",
    "l_curve_corner",
    "relative_rms",
    "modulus_residuals",
    "fit_nonlinear",
    "synthetic_moduli",
]


def kernel_matrix(omega, lam) -> np.ndarray:
    """Matrix ``K`` of shape ``(2M, N)`` with ``[G'; G''] = K @ G_modes`` for the relaxation times ``lam``."""
    x = np.asarray(omega, float)[:, None] * np.asarray(lam, float)[None, :]
    k1, k2 = _maxwell_kernels(x)
    return np.vstack([k1, k2])


def relative_system(omega, Gp, Gpp, lam) -> tuple[np.ndarray, np.ndarray]:
    """Row-scaled system ``A g = 1`` whose residual is the relative deviation of each datum: ``A = K / data``."""
    data = np.concatenate([np.asarray(Gp, float), np.asarray(Gpp, float)])
    if np.any(data <= 0):
        raise ValueError("moduli must be positive")
    return kernel_matrix(omega, lam) / data[:, None], np.ones(data.size)


def condition_number(omega, Gp, Gpp, lam) -> float:
    """2-norm condition number of the row-scaled system after scaling each column to unit length."""
    A, _ = relative_system(omega, Gp, Gpp, lam)
    s = np.linalg.svd(A / np.linalg.norm(A, axis=0), compute_uv=False)
    return float(s[0] / s[-1])


def fit_linear(omega, Gp, Gpp, lam) -> np.ndarray:
    """Mode moduli by unconstrained least squares on the relative deviations (may be negative)."""
    A, b = relative_system(omega, Gp, Gpp, lam)
    scale = np.linalg.norm(A, axis=0)
    g, *_ = np.linalg.lstsq(A / scale, b, rcond=None)
    return g / scale


def nnls(A, b, tol: float = 1e-12, max_iter: int | None = None) -> np.ndarray:
    """Non-negative least squares ``min |A x - b|`` subject to ``x >= 0`` by the active-set method of Lawson and Hanson."""
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    n = A.shape[1]
    max_iter = max_iter or 30 * n
    passive = np.zeros(n, bool)
    x = np.zeros(n)
    w = A.T @ (b - A @ x)
    it = 0
    blocked = np.zeros(n, bool)
    while (~passive & ~blocked).any() and w[~passive & ~blocked].max() > tol * max(1.0, np.abs(A.T @ b).max()):
        j = int(np.argmax(np.where(~passive & ~blocked, w, -np.inf)))
        passive[j] = True
        dropped_new = False
        while True:
            it += 1
            s = np.zeros(n)
            s[passive] = np.linalg.lstsq(A[:, passive], b, rcond=None)[0]
            if s[passive].min() > 0 or it > max_iter:
                break
            bad = passive & (s <= 0)
            zero_step = bad & (x <= tol)
            if np.any(zero_step):
                # Column truncated by lstsq rank threshold at x == 0: drop and block to prevent 0/0 or cycling
                passive[zero_step] = False
                blocked[zero_step] = True
                dropped_new = True
                break
            alpha = np.min(x[bad] / (x[bad] - s[bad]))
            x = x + alpha * (s - x)
            passive &= x > tol
        if not dropped_new and passive.any() and s[passive].min() > 0:
            x = s
            blocked[:] = False
        w = A.T @ (b - A @ x)
        if it > max_iter:
            break
    return np.maximum(x, 0.0)


def fit_nonnegative(omega, Gp, Gpp, lam) -> np.ndarray:
    """Mode moduli by non-negative least squares on the relative deviations."""
    A, b = relative_system(omega, Gp, Gpp, lam)
    scale = np.linalg.norm(A, axis=0)
    return nnls(A / scale, b) / scale


def second_difference(n: int) -> np.ndarray:
    """Second-difference operator of shape ``(n - 2, n)``."""
    if n < 3:
        raise ValueError("second_difference requires at least 3 modes")
    L = np.zeros((n - 2, n))
    for i in range(n - 2):
        L[i, i:i + 3] = (1.0, -2.0, 1.0)
    return L


def _scales(omega, Gp, Gpp, lam):
    """Reference modulus for each mode: the measured ``|G*|`` interpolated at ``omega = 1/lam`` (clamped to the window)."""
    log_w = np.log(np.asarray(omega, float))
    mag = np.hypot(np.asarray(Gp, float), np.asarray(Gpp, float))
    order = np.argsort(log_w)
    return np.exp(np.interp(-np.log(lam), log_w[order], np.log(mag)[order]))


def fit_regularised(omega, Gp, Gpp, lam, alpha: float, nonnegative: bool = True):
    """Tikhonov-regularised fit: minimise ``|A g - 1|^2 + alpha |L (g/s)|^2`` with ``L`` the second difference.

    The mode moduli are divided by reference moduli ``s`` (the measured ``|G*|`` at ``omega = 1/lam``) so that the
    penalty acts on relative variations between neighbouring modes.  Returns ``(g, residual_norm, penalty_norm)``.
    """
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("regularisation parameter alpha must be finite and non-negative")
    lam = np.asarray(lam, float)
    A, b = relative_system(omega, Gp, Gpp, lam)
    s = _scales(np.asarray(omega, float), Gp, Gpp, lam)
    As = A * s
    L = second_difference(lam.size)
    big = np.vstack([As, np.sqrt(alpha) * L])
    rhs = np.concatenate([b, np.zeros(L.shape[0])])
    x = nnls(big, rhs) if nonnegative else np.linalg.lstsq(big, rhs, rcond=None)[0]
    return x * s, float(np.linalg.norm(As @ x - b)), float(np.linalg.norm(L @ x))


def l_curve(omega, Gp, Gpp, lam, alphas, nonnegative: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Residual and penalty norms of the regularised fit for each ``alpha`` (the L-curve)."""
    res = [fit_regularised(omega, Gp, Gpp, lam, a, nonnegative)[1:] for a in alphas]
    return np.array([r[0] for r in res]), np.array([r[1] for r in res])


def l_curve_corner(residual, penalty) -> int:
    """Index of the corner of an L-curve: the point of largest convex curvature of ``log(penalty)`` against ``log(residual)``."""
    res_arr = np.maximum(np.asarray(residual, float), 1e-300)
    pen_arr = np.maximum(np.asarray(penalty, float), 1e-300)
    if res_arr.size < 3 or res_arr.shape != pen_arr.shape:
        raise ValueError("residual and penalty must have equal length >= 3")
    x, y = np.log(res_arr), np.log(pen_arr)
    dx, dy = np.gradient(x), np.gradient(y)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    orient = 1.0 if x[-1] >= x[0] else -1.0
    denom = np.maximum(dx**2 + dy**2, 1e-30) ** 1.5
    curvature = orient * (dx * ddy - dy * ddx) / denom
    interior = curvature[1:-1]
    if np.any(interior > 0.0):
        return int(np.argmax(interior) + 1)
    return int(np.argmax(np.abs(interior)) + 1)


def relative_rms(omega, Gp, Gpp, G, lam) -> float:
    """Root-mean-square relative deviation of the moduli of the modes ``(G, lam)`` from the data."""
    model = kernel_matrix(omega, lam) @ np.asarray(G, float)      # also valid for negative moduli of a plain fit
    r = model / np.concatenate([np.asarray(Gp, float), np.asarray(Gpp, float)]) - 1.0
    return float(np.sqrt(np.mean(r**2)))


def modulus_residuals(p, omega, Gp, Gpp) -> tuple[np.ndarray, np.ndarray]:
    """Relative deviations of ``G'`` and ``G''`` and their Jacobian for the parameters ``p = [ln G_k, ln lam_k]``."""
    p = np.asarray(p, float)
    omega = np.asarray(omega, float)
    data = np.concatenate([np.asarray(Gp, float), np.asarray(Gpp, float)])
    n = p.size // 2
    G, lam = np.exp(p[:n]), np.exp(p[n:])
    k1, k2 = _maxwell_kernels(omega[:, None] * lam[None, :])
    r = np.concatenate([k1 @ G, k2 @ G]) / data - 1.0
    dk1, dk2 = 2.0 * k1 * (1.0 - k1), k2 * (1.0 - 2.0 * k1)          # derivatives with respect to ln(lam)
    J = np.hstack([np.vstack([k1 * G, k2 * G]), np.vstack([dk1 * G, dk2 * G])]) / data[:, None]
    return r, J


def fit_nonlinear(omega, Gp, Gpp, G_init, lam_init, iterations: int = 300, tol: float = 1e-12):
    """Levenberg-Marquardt fit of moduli and relaxation times, in the variables ``ln G_k`` and ``ln lam_k``.

    The residuals are the relative deviations of ``G'`` and ``G''`` (see :func:`modulus_residuals`).  Returns
    ``(G, lam, rms, n_iter)`` with the modes sorted by relaxation time.
    """
    g0, l0 = np.asarray(G_init, float), np.asarray(lam_init, float)
    if g0.shape != l0.shape or g0.size == 0 or np.any(g0 <= 0.0) or np.any(l0 <= 0.0):
        raise ValueError("G_init and lam_init must be non-empty positive arrays of equal shape")
    p = np.concatenate([np.log(g0), np.log(l0)])
    n = p.size // 2
    r, J = modulus_residuals(p, omega, Gp, Gpp)
    cost, mu, n_iter = r @ r, 1e-3, 0
    while n_iter < iterations:
        n_iter += 1
        H, g = J.T @ J, J.T @ r
        step = np.linalg.solve(H + mu * np.diag(np.diag(H) + 1e-12), -g)
        r_new, J_new = modulus_residuals(p + step, omega, Gp, Gpp)
        if r_new @ r_new < cost:
            converged = cost - r_new @ r_new < tol * cost and np.abs(step).max() < 1e-7
            p, r, J, cost, mu = p + step, r_new, J_new, r_new @ r_new, mu / 3.0
            if converged:
                break
        else:
            mu *= 4.0
            if mu > 1e12:
                break
    order = np.argsort(p[n:])
    return np.exp(p[:n])[order], np.exp(p[n:])[order], float(np.sqrt(cost / r.size)), n_iter


def synthetic_moduli(omega, G, lam, noise: float, rng: np.random.Generator):
    """Synthetic data: moduli of the modes ``(G, lam)`` multiplied by ``1 + noise * N(0, 1)`` independently."""
    g1, g2 = dynamic_moduli(omega, G, lam)
    return g1 * (1.0 + noise * rng.standard_normal(g1.shape)), g2 * (1.0 + noise * rng.standard_normal(g2.shape))
