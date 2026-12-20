"""The Lodge rubber-like liquid: the integral form of the upper-convected Maxwell model (Chapter 14).

``tau(t) = int M(t - t') B(t, t') dt'`` with the memory function of a discrete spectrum and the relative Finger
tensor ``B(t, t')`` between a past time and the present.  The stress contains the isotropic part ``G(0) I`` (the
value at rest), which drops out of all stress differences.  Only NumPy is used.
"""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_real_array, as_real_float
from .lve import _maxwell_kernels, _phi0, _phi1, memory_function, modes, relaxation_modulus

__all__ = [
    "deformation_history",
    "relative_finger",
    "shear_strain_history",
    "lodge_stress",
    "step_shear",
    "startup_shear",
    "startup_extension",
    "steady_extension",
    "constrained_recoil",
    "oldroyd_b_shear",
    "oldroyd_b_moduli",
    "stored_energy",
]


def deformation_history(velocity_gradient, t) -> np.ndarray:
    """Deformation gradient ``F(t)`` relative to the state at ``t[0]``, from ``dF/dt = L F`` (substepped RK4).

    ``velocity_gradient`` is a 3 x 3 array or a function of time.  Returns an array of shape ``(len(t), 3, 3)``.
    """
    t_arr = as_real_array(t, "t", ndim=1, min_size=1, strictly_increasing=True)
    if callable(velocity_gradient):
        grad = velocity_gradient
        as_real_array(grad(float(t_arr[0])), "velocity_gradient(t)", shape=(3, 3))
    else:
        L_const = as_real_array(velocity_gradient, "velocity_gradient", shape=(3, 3))

        def grad(_t):
            return L_const

    F = np.zeros((t_arr.size, 3, 3))
    F[0] = np.eye(3)
    for i in range(1, t_arr.size):
        t0 = float(t_arr[i - 1])
        h = float(t_arr[i] - t_arr[i - 1])
        l0 = as_real_array(grad(t0), "velocity_gradient(t)", shape=(3, 3))
        lm = as_real_array(grad(t0 + 0.5 * h), "velocity_gradient(t)", shape=(3, 3))
        l1 = as_real_array(grad(t0 + h), "velocity_gradient(t)", shape=(3, 3))
        l_scale = max(float(np.linalg.norm(l0)), float(np.linalg.norm(lm)), float(np.linalg.norm(l1)))
        n_sub = max(1, int(math.ceil(h * l_scale / 0.1)))
        hs = h / n_sub
        y = F[i - 1]
        for s_idx in range(n_sub):
            ts = t0 + s_idx * hs
            ls = l0 if s_idx == 0 else as_real_array(grad(ts), "velocity_gradient(t)", shape=(3, 3))
            l_half = lm if n_sub == 1 else as_real_array(grad(ts + 0.5 * hs), "velocity_gradient(t)", shape=(3, 3))
            l_end = l1 if s_idx == n_sub - 1 else as_real_array(grad(ts + hs), "velocity_gradient(t)", shape=(3, 3))
            k1 = ls @ y
            k2 = l_half @ (y + 0.5 * hs * k1)
            k3 = l_half @ (y + 0.5 * hs * k2)
            k4 = l_end @ (y + hs * k3)
            y = y + (hs / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        F[i] = y
    return F


def relative_finger(F_now, F_past) -> np.ndarray:
    """Relative Finger tensor ``B(t, t') = F F^T`` with ``F = F(t) F(t')^(-1)``; ``F_past`` may be a stack."""
    fn = as_real_array(F_now, "F_now")
    fp = as_real_array(F_past, "F_past")
    if fn.ndim < 2 or fn.shape[-2:] != (3, 3):
        raise ValueError("F_now must have trailing shape (3, 3)")
    if fp.ndim < 2 or fp.shape[-2:] != (3, 3):
        raise ValueError("F_past must have trailing shape (3, 3)")
    rel = fn @ np.linalg.inv(fp)
    return rel @ np.swapaxes(rel, -1, -2) + 0.0


def shear_strain_history(t_past, t: float, kind: str, value: float):
    """Shear strain ``gamma(t, t')`` accumulated between the past time ``t'`` and ``t`` for two histories.

    ``kind="step"``: a step ``value`` at time zero; ``kind="startup"``: steady shear at rate ``value`` from time zero.
    """
    tp = as_real_array(t_past, "t_past")
    t = as_real_float(t, "t")
    value = as_real_float(value, "value")
    if kind == "step":
        return np.where(tp <= 0.0, value if t > 0 else 0.0, 0.0) + 0.0
    if kind == "startup":
        return value * (t - np.maximum(tp, 0.0)) + 0.0
    raise ValueError("kind must be 'step' or 'startup'")


def lodge_stress(t, F, G, lam) -> np.ndarray:
    """Stress of the Lodge liquid along a sampled deformation history, by the trapezoidal rule over the past.

    ``t`` are increasing times and ``F[i]`` the deformation gradient at ``t[i]`` relative to the rest state at
    ``t[0]`` (at rest before).  Returns the stress, including ``G(0) I``, with shape ``(len(t), 3, 3)``.
    """
    G, lam = modes(G, lam)
    t_arr = as_real_array(t, "t", ndim=1, min_size=1, strictly_increasing=True)
    F_arr = as_real_array(F, "F", shape=(t_arr.size, 3, 3))
    out = np.zeros_like(F_arr)
    Finv = np.linalg.inv(F_arr)
    for i in range(t_arr.size):
        B_rest = F_arr[i] @ F_arr[i].T
        out[i] = float(relaxation_modulus(t_arr[i] - t_arr[0], G, lam)) * B_rest
        if i == 0:
            continue
        rel = F_arr[i] @ Finv[: i + 1]
        B = rel @ np.swapaxes(rel, -1, -2)
        M = memory_function(t_arr[i] - t_arr[: i + 1], G, lam)
        w = np.zeros(i + 1)
        dt = np.diff(t_arr[: i + 1])
        w[:-1] += 0.5 * dt
        w[1:] += 0.5 * dt
        out[i] += np.einsum("j,jab->ab", w * M, B)
    return out + 0.0


def step_shear(t, gamma: float, G, lam):
    """Shear stress and first normal stress difference after a step shear: ``G(t) gamma`` and ``G(t) gamma^2``."""
    gamma = as_real_float(gamma, "gamma")
    Gt = relaxation_modulus(as_real_array(t, "t", non_negative=True), G, lam)
    return Gt * gamma + 0.0, Gt * gamma**2 + 0.0


def startup_shear(t, rate: float, G, lam):
    """Shear stress and first normal stress difference after start-up of steady shear (sum over the modes)."""
    G, lam = modes(G, lam)
    rate = as_real_float(rate, "rate")
    t_e = as_real_array(t, "t", non_negative=True)[..., None]
    x = t_e / lam
    small = x <= 1.0
    xc = np.minimum(x, 750.0)
    ts = np.where(small, t_e, 0.0)
    lam_big = np.where(small, 0.0, lam)
    with np.errstate(over="ignore"):
        t12_modes = np.where(
            small,
            G * rate * ts * _phi0(np.minimum(x, 1.0)),
            G * lam_big * rate * (-np.expm1(-np.where(small, 1.0, x))),
        )
        n1_modes = np.where(
            small,
            2.0 * G * (rate * ts) ** 2 * _phi1(np.minimum(x, 1.0)),
            2.0 * G * (lam_big * rate) ** 2 * (1.0 - np.where(x > 750.0, 0.0, np.exp(-xc) * (1.0 + xc))),
        )
    return np.sum(t12_modes, axis=-1) + 0.0, np.sum(n1_modes, axis=-1) + 0.0


def _principal_excess(t, a, G, lam):
    """Cancellation-free excess principal stress above rest ``G(0)`` for extension rate ``a`` started at ``t = 0``."""
    t_arr, a_arr = np.broadcast_arrays(np.asarray(t, float), np.asarray(a, float))
    t_e = t_arr[..., None]
    a_e = a_arr[..., None]
    c = 1.0 - 2.0 * a_e * lam
    return np.sum(2.0 * G * a_e * t_e * _phi0(c * t_e / lam), axis=-1)


def startup_extension(t, rate, G, lam, m: float = -0.5):
    """Stress differences ``(T11 - T33, T22 - T33)`` after start-up of a steady extensional flow.

    The extension rates along 1, 2, 3 are ``rate``, ``m rate``, ``-(1 + m) rate`` (``m = -1/2`` uniaxial, ``1``
    equibiaxial, ``0`` planar).  For uniaxial extension the second difference is zero.
    """
    G, lam = modes(G, lam)
    m = as_real_float(m, "m")
    scalar = np.ndim(t) == 0 and np.ndim(rate) == 0
    t_arr = as_real_array(t, "t", non_negative=True)
    r = as_real_array(rate, "rate")
    s1, s2, s3 = (_principal_excess(t_arr, a * r, G, lam) for a in (1.0, m, -(1.0 + m)))
    d1, d2 = s1 - s3 + 0.0, s2 - s3 + 0.0
    return (float(d1) + 0.0, float(d2) + 0.0) if scalar else (d1, d2)


def steady_extension(rate, G, lam, m: float = -0.5):
    """Steady stress differences ``(T11 - T33, T22 - T33)`` in extension; ``nan`` if a mode has no steady state."""
    G, lam = modes(G, lam)
    m = as_real_float(m, "m")
    scalar = np.ndim(rate) == 0
    r_in = as_real_array(rate, "rate")
    r = r_in[..., None]
    active = G > 0.0
    G_act, lam_act = G[active], lam[active]
    if G_act.size == 0:
        z = np.zeros(r_in.shape, dtype=float)
        return (0.0, 0.0) if scalar else (z, z.copy())
    s_excess = []
    for a in (1.0, m, -(1.0 + m)):
        c = 1.0 - 2.0 * a * r * lam_act
        ok = np.all(c > 0.0, axis=-1)
        safe_c = np.where(c > 0.0, c, 1.0)
        # Excess over rest G_k: G_k / c - G_k = 2 a rate G_k lam_k / c (cancellation-free at small rate)
        val = np.sum(2.0 * a * r * G_act * lam_act / safe_c, axis=-1)
        s_excess.append(np.where(ok, val, np.nan))
    d1, d2 = s_excess[0] - s_excess[2] + 0.0, s_excess[1] - s_excess[2] + 0.0
    return (float(d1) + 0.0, float(d2) + 0.0) if scalar else (d1, d2)


def constrained_recoil(t, rate: float, G, lam):
    """Recoil strain after steady shear at ``rate`` when the shear stress is suddenly removed and held at zero.

    The mode shear stresses obey ``d tau_k/dt = -gamma_r' G_k - tau_k/lam_k`` with their sum kept at zero, a linear
    system that is solved with the eigenvectors of its symmetrised matrix.  Returns the recovered strain
    (positive) at the times ``t >= 0``; its value at ``t = 0`` is the instantaneous recoil ``eta0 rate/G(0)``.
    """
    G, lam = modes(G, lam)
    rate = as_real_float(rate, "rate")
    t_in = t
    t_arr = as_real_array(t, "t", non_negative=True)
    active = G > 0.0
    G, lam = G[active], lam[active]
    if G.size == 0:
        raise ValueError("at least one mode modulus must be positive")

    order = np.argsort(lam)
    G, lam = G[order], lam[order]
    if lam.size > 1 and np.any(np.diff(lam) == 0.0):
        uniq_lam, inv_idx = np.unique(lam, return_inverse=True)
        G = np.bincount(inv_idx, weights=G)
        lam = uniq_lam

    G0 = float(G.sum())
    s0 = float(np.sum(G * lam)) * rate / G0 + 0.0
    if G.size == 1:
        res = np.full(t_arr.shape, s0, dtype=float)
        return float(res) + 0.0 if np.ndim(t_in) == 0 else res

    tau = G * lam * rate - s0 * G  # mode stresses just after instantaneous recoil
    scale = np.sqrt(G * lam)
    u = np.sqrt(G / (lam * G0))
    M = -np.diag(1.0 / lam) + np.outer(u, u)
    vals, vecs = np.linalg.eigh(M)
    coef = vecs.T @ (tau / scale)
    rate_weights = (scale / lam / G0) @ vecs  # strain rate = sum(tau_k/lam_k)/G0 (negative: recoil)

    # Drop the exact zero constraint eigenmode vals[-1] explicitly; remaining N - 1 modes have vals_nz <= 0
    vals_nz = np.minimum(vals[:-1], 0.0)
    t_flat = np.atleast_1d(t_arr).ravel()
    with np.errstate(over="ignore"):
        z = -np.outer(t_flat, vals_nz)
    small = z <= 1.0
    z_small = np.where(small, z, 0.0)
    safe_neg_v = np.where(-vals_nz > 0.0, -vals_nz, 1.0)[None, :]
    neg_integral = np.where(small, -t_flat[:, None] * _phi0(z_small), np.expm1(-z) / safe_neg_v)
    res = (s0 + neg_integral @ (coef[:-1] * rate_weights[:-1])).reshape(t_arr.shape) + 0.0
    return float(res) + 0.0 if np.ndim(t_in) == 0 else res


def oldroyd_b_shear(rate, eta_s: float, eta_p: float, lam: float):
    """Steady shear stress and first normal stress difference of the Oldroyd-B liquid."""
    eta_s = as_real_float(eta_s, "eta_s", non_negative=True)
    eta_p = as_real_float(eta_p, "eta_p", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    r = as_real_array(rate, "rate")
    return (eta_s + eta_p) * r + 0.0, 2.0 * eta_p * lam * r**2 + 0.0


def oldroyd_b_moduli(omega, eta_s: float, eta_p: float, lam: float):
    """Dynamic moduli of the Oldroyd-B liquid: ``G'`` from polymer mode, ``G''`` from polymer and solvent."""
    eta_s = as_real_float(eta_s, "eta_s", non_negative=True)
    eta_p = as_real_float(eta_p, "eta_p", non_negative=True)
    lam = as_real_float(lam, "lam", positive=True)
    w = as_real_array(omega, "omega")
    k1, k2 = _maxwell_kernels(w * lam)
    Gp = eta_p / lam
    return Gp * k1 + 0.0, Gp * k2 + eta_s * w + 0.0


def stored_energy(stress, G0: float):
    """Elastic energy stored per volume in the Lodge network, ``(tr(tau) - 3 G(0))/2``."""
    G0 = as_real_float(G0, "G0", non_negative=True)
    s = as_real_array(stress, "stress")
    if s.ndim < 2 or s.shape[-2:] != (3, 3):
        raise ValueError("stress must have trailing shape (3, 3)")
    return 0.5 * (np.trace(s, axis1=-2, axis2=-1) - 3.0 * G0) + 0.0
