"""The Lodge rubber-like liquid: the integral form of the upper-convected Maxwell model (Chapter 14).

``tau(t) = int M(t - t') B(t, t') dt'`` with the memory function of a discrete spectrum and the relative Finger
tensor ``B(t, t')`` between a past time and the present.  The stress contains the isotropic part ``G(0) I`` (the
value at rest), which drops out of all stress differences.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .lve import _maxwell_kernels, _phi0, memory_function, modes, relaxation_modulus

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
    """Deformation gradient ``F(t)`` relative to the state at ``t[0]``, from ``dF/dt = L F`` (classical Runge-Kutta).

    ``velocity_gradient`` is a 3 x 3 array or a function of time.  Returns an array of shape ``(len(t), 3, 3)``.
    """
    t = np.asarray(t, float)
    if t.ndim != 1 or t.size < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0.0):
        raise ValueError("t must be a strictly increasing 1D array of at least 2 finite times")
    if callable(velocity_gradient):
        grad = velocity_gradient
    else:
        L_const = np.asarray(velocity_gradient, float)
        if L_const.shape != (3, 3):
            raise ValueError("velocity_gradient must have shape (3, 3)")

        def grad(_t):
            return L_const

    F = np.zeros((t.size, 3, 3))
    F[0] = np.eye(3)
    for i in range(1, t.size):
        h, y = t[i] - t[i - 1], F[i - 1]
        k1 = grad(t[i - 1]) @ y
        k2 = grad(t[i - 1] + 0.5 * h) @ (y + 0.5 * h * k1)
        k3 = grad(t[i - 1] + 0.5 * h) @ (y + 0.5 * h * k2)
        k4 = grad(t[i]) @ (y + h * k3)
        F[i] = y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return F


def relative_finger(F_now, F_past) -> np.ndarray:
    """Relative Finger tensor ``B(t, t') = F F^T`` with ``F = F(t) F(t')^(-1)``; ``F_past`` may be a stack of tensors."""
    rel = np.asarray(F_now, float) @ np.linalg.inv(np.asarray(F_past, float))
    return rel @ np.swapaxes(rel, -1, -2)


def shear_strain_history(t_past, t: float, kind: str, value: float):
    """Shear strain ``gamma(t, t')`` accumulated between the past time ``t'`` and ``t`` for two histories.

    ``kind="step"``: a step ``value`` at time zero; ``kind="startup"``: steady shear at the rate ``value`` from time zero.
    """
    tp = np.asarray(t_past, float)
    if kind == "step":
        return np.where(tp <= 0.0, value if t > 0 else 0.0, 0.0)
    if kind == "startup":
        return value * (t - np.maximum(tp, 0.0))
    raise ValueError("kind must be 'step' or 'startup'")


def lodge_stress(t, F, G, lam) -> np.ndarray:
    """Stress of the Lodge liquid along a sampled deformation history, by the trapezoidal rule over the past.

    ``t`` are increasing times and ``F[i]`` the deformation gradient at ``t[i]`` relative to the rest state at
    ``t[0]`` (the material was at rest before).  Returns the stress, including ``G(0) I``, with shape ``(len(t), 3, 3)``.
    """
    t = np.asarray(t, float)
    F = np.asarray(F, float)
    out = np.zeros_like(F)
    Finv = np.linalg.inv(F)
    for i in range(t.size):
        B_rest = F[i] @ F[i].T
        out[i] = float(relaxation_modulus(t[i] - t[0], G, lam)) * B_rest
        if i == 0:
            continue
        rel = F[i] @ Finv[: i + 1]
        B = rel @ np.swapaxes(rel, -1, -2)
        M = memory_function(t[i] - t[: i + 1], G, lam)
        w = np.zeros(i + 1)
        dt = np.diff(t[: i + 1])
        w[:-1] += 0.5 * dt
        w[1:] += 0.5 * dt
        out[i] += np.einsum("j,jab->ab", w * M, B)
    return out


def step_shear(t, gamma: float, G, lam):
    """Shear stress and first normal stress difference after a step shear strain: ``G(t) gamma`` and ``G(t) gamma^2``."""
    Gt = relaxation_modulus(t, G, lam)
    return Gt * gamma, Gt * gamma**2


def startup_shear(t, rate: float, G, lam):
    """Shear stress and first normal stress difference after start-up of steady shear (sum over the modes)."""
    G, lam = modes(G, lam)
    x = np.asarray(t, float)[..., None] / lam
    return np.sum(G * lam * rate * (-np.expm1(-x)), axis=-1), np.sum(2.0 * G * lam**2 * rate**2 * (1.0 - np.exp(-x) * (1.0 + x)), axis=-1)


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
    scalar = np.ndim(t) == 0 and np.ndim(rate) == 0
    r = np.asarray(rate, float)
    s1, s2, s3 = (_principal_excess(t, a * r, G, lam) for a in (1.0, m, -(1.0 + m)))
    d1, d2 = s1 - s3, s2 - s3
    return (float(d1), float(d2)) if scalar else (d1, d2)


def steady_extension(rate, G, lam, m: float = -0.5):
    """Steady stress differences ``(T11 - T33, T22 - T33)`` in extension; ``nan`` if a mode has no steady state."""
    G, lam = modes(G, lam)
    scalar = np.ndim(rate) == 0
    r = np.asarray(rate, float)[..., None]
    active = G > 0.0
    G_act, lam_act = G[active], lam[active]
    if G_act.size == 0:
        z = np.zeros(np.asarray(rate, float).shape, dtype=float)
        return (0.0, 0.0) if scalar else (z, z.copy())
    s_excess = []
    for a in (1.0, m, -(1.0 + m)):
        c = 1.0 - 2.0 * a * r * lam_act
        ok = np.all(c > 0.0, axis=-1)
        safe_c = np.where(c > 0.0, c, 1.0)
        # Excess over rest G_k: G_k / c - G_k = 2 a rate G_k lam_k / c (cancellation-free at small rate)
        val = np.sum(2.0 * a * r * G_act * lam_act / safe_c, axis=-1)
        s_excess.append(np.where(ok, val, np.nan))
    d1, d2 = s_excess[0] - s_excess[2], s_excess[1] - s_excess[2]
    return (float(d1), float(d2)) if scalar else (d1, d2)


def constrained_recoil(t, rate: float, G, lam) -> np.ndarray:
    """Recoil strain after steady shear at ``rate`` when the shear stress is suddenly removed and held at zero.

    The mode shear stresses obey ``d tau_k/dt = -gamma_r' G_k - tau_k/lam_k`` with their sum kept at zero, a linear
    system that is solved with the eigenvectors of its symmetrised matrix.  Returns the recovered strain
    (positive) at the times ``t >= 0``; its value at ``t = 0`` is the instantaneous recoil ``eta0 rate/G(0)``.
    """
    G, lam = modes(G, lam)
    active = G > 0.0
    G, lam = G[active], lam[active]
    if G.size == 0:
        raise ValueError("at least one mode modulus must be positive")
    t_in = t
    t = np.atleast_1d(np.asarray(t, float))
    G0 = float(G.sum())
    s0 = float(np.sum(G * lam)) * rate / G0
    if G.size == 1:
        res = np.full(t.shape, s0, dtype=float)
        return float(res[0]) if np.ndim(t_in) == 0 else res
    tau = G * lam * rate - s0 * G                                   # mode stresses just after the instantaneous recoil
    # d tau/dt = A tau with A = -diag(1/lam) + G (1/lam)^T / G0; the scaling tau = S y, S = diag(sqrt(G lam)),
    # makes the matrix symmetric, so that the eigenvectors are orthogonal and the solution is well conditioned
    scale = np.sqrt(G * lam)
    u = np.sqrt(G / (lam * G0))
    vals, vecs = np.linalg.eigh(-np.diag(1.0 / lam) + np.outer(u, u))
    coef = vecs.T @ (tau / scale)
    rate_weights = (scale / lam / G0) @ vecs                        # strain rate = sum(tau_k/lam_k)/G0 (negative: recoil)
    big = np.abs(vals) > 1e-12 * np.abs(vals).max()
    with np.errstate(divide="ignore", invalid="ignore"):
        integral = np.where(big, np.expm1(np.outer(t, vals)) / np.where(big, vals, 1.0), t[:, None])
    res = s0 - integral @ (coef * rate_weights)
    return float(res[0]) if np.ndim(t_in) == 0 else res


def oldroyd_b_shear(rate, eta_s: float, eta_p: float, lam: float):
    """Steady shear stress and first normal stress difference of the Oldroyd-B liquid (UCM polymer plus Newtonian solvent)."""
    rate = np.asarray(rate, float)
    return (eta_s + eta_p) * rate, 2.0 * eta_p * lam * rate**2


def oldroyd_b_moduli(omega, eta_s: float, eta_p: float, lam: float):
    """Dynamic moduli of the Oldroyd-B liquid: ``G'`` from the polymer mode, ``G''`` from polymer and solvent."""
    omega = np.asarray(omega, float)
    k1, k2 = _maxwell_kernels(omega * lam)
    Gp = eta_p / lam
    return Gp * k1, Gp * k2 + eta_s * omega


def stored_energy(stress, G0: float) -> np.ndarray:
    """Elastic energy stored per volume in the Lodge network, ``(tr(tau) - 3 G(0))/2`` for a stress that includes ``G(0) I``."""
    stress = np.asarray(stress, float)
    return 0.5 * (np.trace(stress, axis1=-2, axis2=-1) - 3.0 * G0)
