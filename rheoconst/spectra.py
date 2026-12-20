"""Fitting a discrete relaxation spectrum to dynamic moduli (Chapter 11).

The data are storage and loss moduli at ``M`` frequencies.  With the relaxation times fixed the model is linear in
the mode moduli; the fit minimises the sum of squared *relative* deviations.  Plain, non-negative and regularised
least squares are provided, and a Levenberg-Marquardt fit in which the relaxation times are adjusted as well.
Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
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
    w = as_real_array(omega, "omega", positive=True, ndim=1, min_size=1)
    la = as_real_array(lam, "lam", positive=True, ndim=1, min_size=1)
    k1, k2 = _maxwell_kernels(w[:, None] * la[None, :])
    return np.vstack([k1, k2])


def relative_system(omega, Gp, Gpp, lam) -> tuple[np.ndarray, np.ndarray]:
    """Row-scaled system ``A g = 1`` whose residual is the relative deviation of each datum: ``A = K / data``."""
    w = as_real_array(omega, "omega", positive=True, ndim=1, min_size=1)
    la = as_real_array(lam, "lam", positive=True, ndim=1, min_size=1)
    gp = as_real_array(Gp, "Gp", positive=True, shape=w.shape)
    gpp = as_real_array(Gpp, "Gpp", positive=True, shape=w.shape)
    data = np.concatenate([gp, gpp])
    return kernel_matrix(w, la) / data[:, None], np.ones(data.size)


def condition_number(omega, Gp, Gpp, lam) -> float:
    """2-norm condition number of the row-scaled system after scaling each column to unit length."""
    A, _ = relative_system(omega, Gp, Gpp, lam)
    if A.shape[1] > A.shape[0]:
        return math.inf
    col_norm = np.linalg.norm(A, axis=0)
    if np.any(col_norm == 0.0):
        return math.inf
    s = np.linalg.svd(A / col_norm, compute_uv=False)
    if s[-1] == 0.0:
        return math.inf
    return float(s[0] / s[-1])


def fit_linear(omega, Gp, Gpp, lam) -> np.ndarray:
    """Mode moduli by unconstrained least squares on the relative deviations (may be negative)."""
    A, b = relative_system(omega, Gp, Gpp, lam)
    scale = np.linalg.norm(A, axis=0)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    g, *_ = np.linalg.lstsq(A / safe_scale, b, rcond=None)
    return np.where(scale > 0.0, g / safe_scale, 0.0) + 0.0


def nnls(A, b, tol: float = 1e-12, max_iter: int | None = None) -> np.ndarray:
    """Non-negative least squares ``min |A x - b|`` subject to ``x >= 0`` (scale-invariant Lawson-Hanson)."""
    A_arr = as_real_array(A, "A", ndim=2, min_size=1)
    b_arr = as_real_array(b, "b", ndim=1, shape=(A_arr.shape[0],))
    tol = as_real_float(tol, "tol", positive=True)
    n = A_arr.shape[1]
    max_iter = 30 * n if max_iter is None else as_int_param(max_iter, "max_iter", min_value=1)

    b_max = float(np.max(np.abs(b_arr)))
    if b_max == 0.0:
        return np.zeros(n, dtype=float)
    b_scaled = b_arr / b_max
    b_unit_norm = float(np.linalg.norm(b_scaled))
    if b_unit_norm == 0.0:
        return np.zeros(n, dtype=float)
    b_hat = b_scaled / b_unit_norm

    col_max = np.max(np.abs(A_arr), axis=0)
    zero_col = col_max == 0.0
    safe_col_max = np.where(zero_col, 1.0, col_max)
    A_scaled = A_arr / safe_col_max
    col_unit_norm = np.linalg.norm(A_scaled, axis=0)
    zero_col = zero_col | (col_unit_norm == 0.0)
    safe_unit_norm = np.where(zero_col, 1.0, col_unit_norm)
    A_hat = np.where(zero_col, 0.0, A_scaled / safe_unit_norm)

    grad_scale = np.maximum(np.abs(A_hat).T @ np.abs(b_hat), 1.0e-300)
    passive = np.zeros(n, dtype=bool)
    blocked = zero_col.copy()
    x_hat = np.zeros(n, dtype=float)
    w = A_hat.T @ (b_hat - A_hat @ x_hat)
    it = 0
    s = np.zeros(n, dtype=float)

    while True:
        eligible = (~passive) & (~blocked) & (w > tol * grad_scale)
        if not np.any(eligible):
            break
        prev_passive = passive.copy()
        j = int(np.argmax(np.where(eligible, w / grad_scale, -np.inf)))
        passive[j] = True
        while passive.any():
            it += 1
            s[:] = 0.0
            s[passive] = np.linalg.lstsq(A_hat[:, passive], b_hat, rcond=None)[0]
            if s[passive].min() > 0.0:
                x_hat = s.copy()
                if not np.array_equal(passive, prev_passive):
                    blocked = zero_col.copy()
                break
            if it > max_iter:
                break
            bad = passive & (s <= 0.0)
            zero_step = bad & (x_hat == 0.0)
            if np.any(zero_step):
                x_hat[zero_step] = 0.0
                passive[zero_step] = False
                blocked[zero_step] = True
                continue
            bad_idx = np.flatnonzero(bad)
            ratios = x_hat[bad_idx] / (x_hat[bad_idx] - s[bad_idx])
            min_pos = int(np.argmin(ratios))
            alpha = float(ratios[min_pos])
            x_prev = x_hat.copy()
            x_hat = x_hat + alpha * (s - x_hat)
            x_hat[bad_idx[min_pos]] = 0.0
            drop = passive & ((x_hat <= 0.0) | (bad & (x_hat <= tol * x_prev)))
            x_hat[drop] = 0.0
            passive[drop] = False
        if not passive.any():
            x_hat[:] = 0.0
            if not np.array_equal(passive, prev_passive):
                blocked = zero_col.copy()
        w = A_hat.T @ (b_hat - A_hat @ x_hat)
        if it > max_iter:
            break

    x_hat = np.maximum(x_hat, 0.0)
    out = np.where(zero_col, 0.0, x_hat * (b_max / safe_col_max) * (b_unit_norm / safe_unit_norm))
    return out + 0.0


def fit_nonnegative(omega, Gp, Gpp, lam) -> np.ndarray:
    """Mode moduli by non-negative least squares on the relative deviations."""
    A, b = relative_system(omega, Gp, Gpp, lam)
    return nnls(A, b)


def second_difference(n: int) -> np.ndarray:
    """Second-difference operator of shape ``(n - 2, n)``."""
    n = as_int_param(n, "n", min_value=3)
    L = np.zeros((n - 2, n))
    for i in range(n - 2):
        L[i, i : i + 3] = (1.0, -2.0, 1.0)
    return L


def _scales(omega, Gp, Gpp, lam):
    """Reference modulus for each mode: measured ``|G*|`` interpolated at ``omega = 1/lam`` (clamped to window)."""
    log_w = np.log(np.asarray(omega, float))
    mag = np.hypot(np.asarray(Gp, float), np.asarray(Gpp, float))
    order = np.argsort(log_w)
    return np.exp(np.interp(-np.log(lam), log_w[order], np.log(mag)[order]))


def fit_regularised(omega, Gp, Gpp, lam, alpha: float, nonnegative: bool = True):
    """Tikhonov-regularised fit: minimise ``|A g - 1|^2 + alpha |L (g/s)|^2`` with ``L`` the second difference.

    The mode moduli are divided by reference moduli ``s`` (the measured ``|G*|`` at ``omega = 1/lam``) so that the
    penalty acts on relative variations between neighbouring modes.  Returns ``(g, residual_norm, penalty_norm)``.
    """
    alpha = as_real_float(alpha, "alpha", non_negative=True)
    la = as_real_array(lam, "lam", positive=True, ndim=1, min_size=3)
    A, b = relative_system(omega, Gp, Gpp, la)
    w = as_real_array(omega, "omega", positive=True, ndim=1, min_size=1)
    s = _scales(w, Gp, Gpp, la)
    As = A * s
    L = second_difference(la.size)
    big = np.vstack([As, math.sqrt(alpha) * L])
    rhs = np.concatenate([b, np.zeros(L.shape[0])])
    x = nnls(big, rhs) if nonnegative else np.linalg.lstsq(big, rhs, rcond=None)[0]
    return x * s + 0.0, float(np.linalg.norm(As @ x - b)), float(np.linalg.norm(L @ x))


def l_curve(omega, Gp, Gpp, lam, alphas, nonnegative: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Residual and penalty norms of the regularised fit for each ``alpha`` (the L-curve)."""
    alpha_arr = as_real_array(alphas, "alphas", non_negative=True, ndim=1, min_size=1)
    res = [fit_regularised(omega, Gp, Gpp, lam, float(a), nonnegative)[1:] for a in alpha_arr]
    return np.array([r[0] for r in res]), np.array([r[1] for r in res])


def l_curve_corner(residual, penalty) -> int:
    """Index of the L-curve corner: largest convex Menger curvature of ``log(penalty)`` vs ``log(residual)``."""
    res_arr = as_real_array(residual, "residual", non_negative=True, ndim=1, min_size=3)
    pen_arr = as_real_array(penalty, "penalty", non_negative=True, shape=res_arr.shape)
    valid_idx = np.flatnonzero((res_arr > 0.0) & (pen_arr > 0.0))
    if valid_idx.size < 3:
        if valid_idx.size == 0:
            return 1
        return int(np.clip(valid_idx[valid_idx.size // 2], 1, res_arr.size - 2))

    x_all = np.log(res_arr[valid_idx])
    y_all = np.log(pen_arr[valid_idx])
    diag = float(np.hypot(x_all.max() - x_all.min(), y_all.max() - y_all.min()))
    if diag == 0.0:
        return int(np.clip(valid_idx[valid_idx.size // 2], 1, res_arr.size - 2))

    min_step = 1e-3 * diag
    keep = [0]
    for k in range(1, valid_idx.size):
        if math.hypot(float(x_all[k] - x_all[keep[-1]]), float(y_all[k] - y_all[keep[-1]])) >= min_step:
            keep.append(k)
    last = valid_idx.size - 1
    if keep[-1] != last:
        dist_last = math.hypot(float(x_all[last] - x_all[keep[-1]]), float(y_all[last] - y_all[keep[-1]]))
        if len(keep) >= 2 and dist_last < 0.5 * min_step:
            keep[-1] = last
        else:
            keep.append(last)

    if len(keep) < 3:
        keep = list(range(valid_idx.size))

    x = x_all[keep]
    y = y_all[keep]
    dx1, dy1 = x[1:-1] - x[:-2], y[1:-1] - y[:-2]
    dx2, dy2 = x[2:] - x[1:-1], y[2:] - y[1:-1]
    dx12, dy12 = x[2:] - x[:-2], y[2:] - y[:-2]
    d1 = np.hypot(dx1, dy1)
    d2 = np.hypot(dx2, dy2)
    d12 = np.hypot(dx12, dy12)
    orient = 1.0 if x[-1] >= x[0] else -1.0
    denom = np.maximum(d1 * d2 * d12, 1e-300)
    curvature = 2.0 * orient * (dx1 * dy2 - dy1 * dx2) / denom

    if np.any(curvature > 0.0):
        best_sub = int(np.argmax(curvature)) + 1
    else:
        best_sub = int(np.argmax(np.abs(curvature))) + 1
    orig = int(valid_idx[keep[best_sub]])
    return int(np.clip(orig, 1, res_arr.size - 2))


def relative_rms(omega, Gp, Gpp, G, lam) -> float:
    """Root-mean-square relative deviation of the moduli of the modes ``(G, lam)`` from the data."""
    w = as_real_array(omega, "omega", positive=True, ndim=1, min_size=1)
    la = as_real_array(lam, "lam", positive=True, ndim=1, min_size=1)
    gp = as_real_array(Gp, "Gp", positive=True, shape=w.shape)
    gpp = as_real_array(Gpp, "Gpp", positive=True, shape=w.shape)
    g_arr = as_real_array(G, "G", shape=la.shape)
    model = kernel_matrix(w, la) @ g_arr  # also valid for negative moduli of a plain fit
    r = model / np.concatenate([gp, gpp]) - 1.0
    return float(np.sqrt(np.mean(r**2)))


def modulus_residuals(p, omega, Gp, Gpp) -> tuple[np.ndarray, np.ndarray]:
    """Relative deviations of ``G'`` and ``G''`` and their Jacobian for the parameters ``p = [ln G_k, ln lam_k]``."""
    p_arr = as_real_array(p, "p", ndim=1, min_size=2)
    if p_arr.size % 2 != 0:
        raise ValueError("p must have even length [ln G_k, ln lam_k]")
    w = as_real_array(omega, "omega", positive=True, ndim=1, min_size=1)
    gp = as_real_array(Gp, "Gp", positive=True, shape=w.shape)
    gpp = as_real_array(Gpp, "Gpp", positive=True, shape=w.shape)
    data = np.concatenate([gp, gpp])
    n = p_arr.size // 2
    G, lam = np.exp(p_arr[:n]), np.exp(p_arr[n:])
    k1, k2 = _maxwell_kernels(w[:, None] * lam[None, :])
    r = np.concatenate([k1 @ G, k2 @ G]) / data - 1.0
    dk1, dk2 = 2.0 * k1 * (1.0 - k1), k2 * (1.0 - 2.0 * k1)  # derivatives with respect to ln(lam)
    J = np.hstack([np.vstack([k1 * G, k2 * G]), np.vstack([dk1 * G, dk2 * G])]) / data[:, None]
    return r, J


def fit_nonlinear(omega, Gp, Gpp, G_init, lam_init, iterations: int = 300, tol: float = 1e-12):
    """Levenberg-Marquardt fit of moduli and relaxation times, in the variables ``ln G_k`` and ``ln lam_k``.

    The residuals are the relative deviations of ``G'`` and ``G''`` (see :func:`modulus_residuals`).  Returns
    ``(G, lam, rms, n_iter)`` with the modes sorted by relaxation time.
    """
    w = as_real_array(omega, "omega", positive=True, ndim=1, min_size=1)
    gp = as_real_array(Gp, "Gp", positive=True, shape=w.shape)
    gpp = as_real_array(Gpp, "Gpp", positive=True, shape=w.shape)
    g0 = as_real_array(G_init, "G_init", positive=True, ndim=1, min_size=1)
    l0 = as_real_array(lam_init, "lam_init", positive=True, shape=g0.shape)
    iterations = as_int_param(iterations, "iterations", min_value=1)
    tol = as_real_float(tol, "tol", positive=True)

    p = np.concatenate([np.log(g0), np.log(l0)])
    n = p.size // 2
    r, J = modulus_residuals(p, w, gp, gpp)
    cost, mu, n_iter = float(r @ r), 1e-3, 0
    while n_iter < iterations:
        n_iter += 1
        H, g = J.T @ J, J.T @ r
        try:
            step = np.linalg.solve(H + mu * np.diag(np.diag(H) + 1e-12), -g)
        except np.linalg.LinAlgError:
            mu *= 4.0
            if mu > 1e12:
                break
            continue
        p_try = p + step
        if not np.all(np.isfinite(p_try)) or np.any(np.abs(p_try) > 700.0):
            mu *= 4.0
            if mu > 1e12:
                break
            continue
        r_new, J_new = modulus_residuals(p_try, w, gp, gpp)
        cost_new = float(r_new @ r_new)
        if cost_new < cost:
            converged = cost - cost_new < tol * cost and float(np.abs(step).max()) < 1e-7
            p, r, J, cost, mu = p_try, r_new, J_new, cost_new, max(mu / 3.0, 1e-15)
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
    noise = as_real_float(noise, "noise", non_negative=True)
    g1, g2 = dynamic_moduli(omega, G, lam)
    return g1 * (1.0 + noise * rng.standard_normal(g1.shape)), g2 * (1.0 + noise * rng.standard_normal(g2.shape))
