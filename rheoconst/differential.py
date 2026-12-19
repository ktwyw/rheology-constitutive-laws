"""Maxwell-type differential models: Giesekus, Phan-Thien-Tanner, Larson, White-Metzner, Johnson-Segalman (Chapter 16).

All have the form ``tau_uc + f_c(tau, D) + tau/lam + f_d(tau) = 2 G D`` with the upper-convected derivative
``tau_uc``.  Each factory returns a rate function ``rate(tau, L, eta0, lam)`` with the signature used by
:func:`rheoconst.convected.integrate_stress`, where ``eta0 = G lam`` is the viscosity of the mode.  Only NumPy is used.
"""

from __future__ import annotations

import numpy as np

from .kinematics import rate_of_deformation

__all__ = [
    "ucm",
    "giesekus",
    "phan_thien_tanner",
    "larson",
    "white_metzner",
    "johnson_segalman",
    "steady_stress",
    "steady_shear",
    "steady_extension",
    "step_shear_damping",
    "giesekus_shear_exact",
    "giesekus_uniaxial_exact",
    "johnson_segalman_shear_exact",
    "white_metzner_shear_exact",
]


def _base(tau, L, eta0, lam):
    """Upper-convected Maxwell rate: ``L tau + tau L^T - tau/lam + 2 G D``; returns it with ``D`` and ``G``."""
    D = rate_of_deformation(L)
    G = eta0 / lam
    return L @ tau + tau @ L.T - tau / lam + 2.0 * G * D, D, G


def ucm():
    """Upper-convected Maxwell model (``f_c = f_d = 0``)."""
    def rate(tau, L, eta0, lam):
        return _base(tau, L, eta0, lam)[0]
    return rate


def giesekus(alpha: float):
    """Giesekus model: ``f_d = (alpha/(lam G)) tau.tau``, ``0 <= alpha <= 1``."""
    def rate(tau, L, eta0, lam):
        base, _, G = _base(tau, L, eta0, lam)
        return base - alpha / (lam * G) * tau @ tau
    return rate


def phan_thien_tanner(epsilon: float, xi: float = 0.0, exponential: bool = True):
    """Phan-Thien-Tanner model: ``f_c = xi (D.tau + tau.D)`` and ``f_d = [Y(tr tau) - 1] tau/lam``.

    ``Y = exp(epsilon tr(tau)/G)`` for the exponential form and ``1 + epsilon tr(tau)/G`` for the linear form.
    """
    def rate(tau, L, eta0, lam):
        base, D, G = _base(tau, L, eta0, lam)
        x = epsilon * np.trace(tau) / G
        y = np.exp(x) if exponential else 1.0 + x
        return base - xi * (D @ tau + tau @ D) - (y - 1.0) * tau / lam
    rate.slip = xi
    return rate


def larson(alpha: float):
    """Larson's partially extending model: ``f_c = (2 alpha/(3 G)) (D:tau) (tau + G I)``."""
    def rate(tau, L, eta0, lam):
        base, D, G = _base(tau, L, eta0, lam)
        return base - 2.0 * alpha / (3.0 * G) * np.sum(D * tau) * (tau + G * np.eye(3))
    return rate


def white_metzner(a: float):
    """White-Metzner model: ``f_c = a sqrt(2 D:D) tau``, a relaxation time ``lam/(1 + a lam rate)``."""
    def rate(tau, L, eta0, lam):
        base, D, _ = _base(tau, L, eta0, lam)
        return base - a * np.sqrt(2.0 * np.sum(D * D)) * tau
    return rate


def johnson_segalman(xi: float):
    """Johnson-Segalman model: ``f_c = xi (D.tau + tau.D)`` (a Gordon-Schowalter derivative with slip parameter ``xi``)."""
    def rate(tau, L, eta0, lam):
        base, D, _ = _base(tau, L, eta0, lam)
        return base - xi * (D @ tau + tau @ D)
    rate.slip = xi
    return rate


def _newton(rate, L, eta0, lam, tau, iterations: int = 40, tol: float = 1e-13):
    """Newton iteration for ``rate(tau) = 0`` in the six independent stress components, with a numerical Jacobian."""
    idx = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    G = eta0 / lam

    def pack(t):
        return np.array([t[i, j] for i, j in idx])

    def unpack(v):
        t = np.zeros((3, 3))
        for k, (i, j) in enumerate(idx):
            t[i, j] = t[j, i] = v[k]
        return t

    def scale(v):                       # size of the individual terms of the rate, for a relative tolerance
        return (G + np.abs(v).max()) * (1.0 / lam + np.abs(L).max())

    v = pack(tau)
    for k in range(iterations):
        r = pack(rate(unpack(v), L, eta0, lam))
        converged = k >= 2 and np.abs(r).max() < tol * scale(v)      # two steps at least: small normal stresses need them
        J = np.zeros((6, 6))
        for j in range(6):
            dv = np.zeros(6)
            dv[j] = 1e-6 * G + 1e-7 * abs(v[j])
            J[:, j] = (pack(rate(unpack(v + dv), L, eta0, lam)) - pack(rate(unpack(v - dv), L, eta0, lam))) / (2 * dv[j])
        step = np.linalg.solve(J, -r)
        if not np.all(np.isfinite(step)):
            return unpack(v), False
        v = v + step
        if converged:                   # one more step after convergence polishes the small components
            return unpack(v), True
    return unpack(v), bool(np.abs(pack(rate(unpack(v), L, eta0, lam))).max() < 1e-8 * scale(v))


def _admissible(tau, G, slip) -> bool:
    """True if the structure tensor ``I + (1 - slip) tau/G`` is positive semidefinite (allowing boundary ``c = 0`` at ``alpha = 1``)."""
    return bool(np.linalg.eigvalsh(np.eye(3) + (1.0 - slip) * tau / G).min() > -1e-9)


def steady_stress(rate, L, eta0: float, lam: float, growth: float = 1.25) -> np.ndarray:
    """Steady stress of one mode in the homogeneous flow ``L``, by continuation from slow flow.

    The velocity gradient is scaled up from a Weissenberg number of 0.01 in steps of the factor ``growth``; each
    steady state is found by Newton's method starting from the previous one, and the step is reduced when the
    iteration fails or leaves the physical branch (positive-definite structure tensor ``I + (1 - xi) tau/G``).
    Returns an array of ``nan`` where the branch of solutions that starts at rest ends.
    """
    L = np.asarray(L, float)
    size = np.sqrt(2.0 * np.sum(rate_of_deformation(L) ** 2)) * lam
    if size == 0.0:
        return np.zeros((3, 3))
    G, slip = eta0 / lam, getattr(rate, "slip", 0.0)
    s = min(1.0, 0.01 / size)
    tau, ok = _newton(rate, L * s, eta0, lam, 2.0 * eta0 * rate_of_deformation(L) * s)
    if not ok:
        return np.full((3, 3), np.nan)
    factor = growth
    with np.errstate(over="ignore", invalid="ignore"):
        while s < 1.0:
            s_new = min(1.0, s * factor)
            trial, ok = _newton(rate, L * s_new, eta0, lam, tau)
            if ok and np.all(np.isfinite(trial)) and _admissible(trial, G, slip):
                s, tau = s_new, trial
                factor = min(growth, factor**1.5)
            else:                                   # a smaller step in the rate; give up when the branch ends
                factor = np.sqrt(factor)
                if factor < 1.0 + 1e-4:
                    return np.full((3, 3), np.nan)
    return tau


def steady_shear(rate, shear_rate, eta0, lam):
    """Steady ``(eta, psi1, psi2)`` in shear, summed over the modes ``eta0[k]``, ``lam[k]`` (scalars or arrays)."""
    eta0, lam = np.atleast_1d(np.asarray(eta0, float)), np.atleast_1d(np.asarray(lam, float))
    rates = np.atleast_1d(np.asarray(shear_rate, float))
    out = np.zeros((rates.size, 3))
    for i, r in enumerate(rates):
        if r == 0.0:
            # Evaluate slow-flow second-order limit cleanly via tiny probing rate 1e-6 / lam.max()
            r_probe = 1e-6 / float(lam.max())
            L = np.zeros((3, 3))
            L[0, 1] = r_probe
            tau = sum(steady_stress(rate, L, e, la) for e, la in zip(eta0, lam))
            out[i] = float(np.sum(eta0)), (tau[0, 0] - tau[1, 1]) / r_probe**2, (tau[1, 1] - tau[2, 2]) / r_probe**2
            continue
        L = np.zeros((3, 3))
        L[0, 1] = r
        tau = sum(steady_stress(rate, L, e, la) for e, la in zip(eta0, lam))
        out[i] = tau[0, 1] / r, (tau[0, 0] - tau[1, 1]) / r**2, (tau[1, 1] - tau[2, 2]) / r**2
    return out if np.ndim(shear_rate) else out[0]


def steady_extension(rate, extension_rate, eta0, lam, m: float = -0.5):
    """Steady extensional viscosity ``(tau11 - tau33)/rate`` summed over the modes; ``nan`` where no admissible steady state exists.

    The extension rates along 1, 2, 3 are ``rate``, ``m rate``, ``-(1 + m) rate``.
    """
    eta0, lam = np.atleast_1d(np.asarray(eta0, float)), np.atleast_1d(np.asarray(lam, float))
    rates = np.atleast_1d(np.asarray(extension_rate, float))
    out = np.zeros(rates.size)
    for i, r in enumerate(rates):
        if r == 0.0:
            out[i] = 2.0 * (2.0 + m) * float(np.sum(eta0))
            continue
        L = np.diag([r, m * r, -(1.0 + m) * r])
        tau = sum(steady_stress(rate, L, e, la) for e, la in zip(eta0, lam))
        out[i] = (tau[0, 0] - tau[2, 2]) / r
    out[out <= 0.0] = np.nan          # a negative viscosity is the unphysical branch beyond a singularity
    return out if np.ndim(extension_rate) else float(out[0])


def step_shear_damping(rate, gamma, steps: int = 400) -> np.ndarray:
    """Damping function right after a step shear, ``tau12/(G gamma)``, from a ramp much faster than relaxation.

    The model is integrated with the classical Runge-Kutta method through a shear ``gamma`` imposed in the time
    ``1e-6 lam``; ``G = 1`` and ``lam = 1`` are used, since the result does not depend on them.
    """
    gammas = np.atleast_1d(np.asarray(gamma, float))
    out = np.zeros(gammas.size)
    for i, g in enumerate(gammas):
        if g == 0.0:
            out[i] = 1.0
            continue
        L = np.zeros((3, 3))
        L[0, 1] = g / 1e-6
        tau, h = np.zeros((3, 3)), 1e-6 / steps
        for _ in range(steps):
            k1 = rate(tau, L, 1.0, 1.0)
            k2 = rate(tau + 0.5 * h * k1, L, 1.0, 1.0)
            k3 = rate(tau + 0.5 * h * k2, L, 1.0, 1.0)
            k4 = rate(tau + h * k3, L, 1.0, 1.0)
            tau = tau + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i] = tau[0, 1] / g
    return out if np.ndim(gamma) else float(out[0])


def giesekus_shear_exact(shear_rate, eta0: float, lam: float, alpha: float):
    """Closed-form steady ``(eta, psi1, psi2)`` of the Giesekus model in shear (``0 <= alpha <= 1``)."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("Giesekus mobility factor alpha must lie in [0, 1]")
    scalar = np.ndim(shear_rate) == 0
    w = lam * np.asarray(shear_rate, float)
    s = np.sqrt(1.0 + 16.0 * alpha * (1.0 - alpha) * w**2)
    chi = np.sqrt(2.0 / (s + 1.0))                                    # chi^2 = 2/(s + 1), without cancellation
    # Factor out 2*(1 - alpha) so f = (alpha * q_w2 * w^2) / (alpha * q_w2 * w^2 + chi) has no 0/0 at w=0, alpha=0 or alpha=1
    q_w2 = 8.0 / ((s + 1.0) ** 2 * (1.0 + chi))
    q = alpha * q_w2 * w**2
    den = q + chi
    f = q / den
    one_minus_f = chi / den
    f_over_alpha_w2 = q_w2 / den
    eta = eta0 * one_minus_f**2 / (1.0 + (1.0 - 2.0 * alpha) * f)
    psi1 = 2.0 * eta0 * lam * q_w2 * (1.0 - alpha * f) / chi
    psi2 = -eta0 * lam * alpha * f_over_alpha_w2 + 0.0
    if scalar:
        return float(eta), float(psi1), float(psi2)
    return eta, psi1, psi2


def giesekus_uniaxial_exact(extension_rate, eta0: float, lam: float, alpha: float):
    """Closed-form steady uniaxial extensional viscosity of the Giesekus model (``0 <= alpha <= 1``)."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("Giesekus mobility factor alpha must lie in [0, 1]")
    scalar = np.ndim(extension_rate) == 0
    x = lam * np.asarray(extension_rate, float)
    if alpha == 0.0:
        ok = (x > -1.0) & (x < 0.5)
        xs = np.where(ok, x, 0.0)
        out = np.where(ok, 2.0 * eta0 / (1.0 - 2.0 * xs) + eta0 / (1.0 + xs), np.nan)
        return float(out) if scalar else out
    b = 1.0 - 2.0 * alpha
    root_a = np.sqrt(1.0 - 4.0 * b * x + 4.0 * x**2)
    root_b = np.sqrt(1.0 + 2.0 * b * x + x**2)
    # Citardauq rationalization avoids 0/0 as alpha -> 0 and cancellation at x -> 0
    x_nz = np.where(x == 0.0, 1.0, x)
    c_a = 1.0 - 2.0 * x
    term_a = np.where(c_a >= 0.0, 4.0 / (c_a + root_a), (root_a - c_a) / (2.0 * alpha * x_nz))
    c_b = 1.0 + x
    term_b = np.where(c_b >= 0.0, 2.0 / (c_b + root_b), (c_b - root_b) / (2.0 * alpha * x_nz))
    out = eta0 * (term_a + term_b)
    return float(out) if scalar else out


def johnson_segalman_shear_exact(shear_rate, eta0: float, lam: float, xi: float):
    """Closed-form steady ``(eta, psi1, psi2)`` of the Johnson-Segalman model: all three thin as ``1/(1 + xi(2 - xi) Wi^2)``."""
    w = lam * np.asarray(shear_rate, float)
    den = 1.0 + xi * (2.0 - xi) * w**2
    return eta0 / den, 2.0 * eta0 * lam / den, -xi * eta0 * lam / den


def white_metzner_shear_exact(shear_rate, eta0: float, lam: float, a: float):
    """Closed-form steady ``(eta, psi1, psi2)`` of the White-Metzner model."""
    den = 1.0 + a * lam * np.abs(np.asarray(shear_rate, float))
    return eta0 / den, 2.0 * eta0 * lam / den**2, np.zeros_like(den)
